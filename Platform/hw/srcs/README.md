# NPU RTL 閱讀指南：Final Project（BERT-Medium INT8 GEMM NPU）

這份文件對照本目錄目前的 RTL。NPU 負責 BERT 的 FULLY_CONNECTED 與 BATCH_MATMUL：16×16 weight-stationary systolic array（pack2，一顆 DSP48E1 算兩個 PE），硬體 requant（PPU），2-D DMA，以及硬體 zero-point 項。另外有 elementwise 查表引擎（ADD / SUB / MUL / SQUARED_DIFFERENCE：out = T[x][y]，T 是 Prepare 時建好的 256×256 表）。

## 1. 模組

```text
NPU.v                         指令 decode、top FSM（IDLE/PREP/SPAN/COH/EXEC/WAIT）、CPU 回應
├── NPU_GemmCore.v            A / B / C / Q / CT / R buffer、skew / deskew、C 累加、4 條 PPU、輸出 FIFO
│   ├── NPU_GemmSeq.v         排程：preload FSM（權重進 shadow）、stream FSM、drain issue
│   ├── NPU_PEArray.v         16 (k) × 16 (n) WS 陣列，頂端打包 w1·2^16 + w0
│   │   └── NPU_PE.v          兩個 PE 共用一顆 DSP48E1（pack2），psum 加法在 fabric
│   └── NPU_PPU.v             requant：和 TFLM MultiplyByQuantizedMultiplier（double rounding）逐 bit 相同
├── NPU_TileReader.v          2-D 讀取 DMA：任意對齊、dense / strided rows、補零到 16 的倍數、2 個 burst 在途
├── NPU_TileLoader.v          4-byte group → buffer 位址（A、B n-major、B k-major、Q）；row / column sum
├── NPU_OutWriter.v           結果逐列寫回（丟掉 padding 欄；列與列之間不等 write response）
│   └── NPU_VectorWriter.v    任意對齊、WSTRB、burst 分段
├── NPU_EwCore.v              elementwise / row 引擎：LUT、COPY、RSUM、softmax STAT / OUT、ARITH（ADD / MUL / SQD）→ 輸出 FIFO
│   └── NPU_SmRecip.v         softmax 每列倒數：GetReciprocal（gemmlowp 牛頓法）同一套 int32 步驟，31 cycles
├── NPU_CohMaint.v            一段位址 → D-cache clean / flush（16 條 line 以上改用 set walk）
└── AXI4_Master_Interface.v   唯一的 AXI master（讀、寫各最多 2 個 burst 在途，讀寫互不等待）
sources_1/imports/dcache_coh_port.v   CPU 端：CPU 等 NPU 指令時借用 dcache 做 line clean / flush，或範圍 set walk
sources_1/imports/dcache_pro.v        set walk（原本 fence.i 的 CL_SCAN）加上範圍比對與 invalidate
```

## 2. 計算

一個 tile（M × K 乘 K × N，K 不切）：

```
C[m][n] = clamp( MultiplyByQuantizedMultiplier( Σk A[m][k]·B[k][n] + bias[n] + CT[n] + R[m], mult, shift ) + out_zp )
CT[n]   = oa · Σk B[k][n] + K·oa·ob        （B loader 算）
R[m]    = ob · Σk A[m][k]                 （A loader 算）
```

所以 `Σ (A + oa)(B + ob) + bias` 和 TFLM 的 FullyConnected（per-tensor，input / filter offset）與 BatchMatMul 完全相同。

Buffer（`NPU_GemmCore` 參數）：A 128 KiB（`M·ceil(K/16) ≤ 8192`）、B 32 KiB × 2 bank（每個 bank `ceil(N/16)·ceil(K/16) ≤ 128`；一個 bank 在算時，另一個可以同時載入下一個 tile）、C 64 KiB int32（`M·ceil(N/16) ≤ 1024`）、Q 2048 channel、CT 512 channel、R 1024 row。

Elementwise / row 引擎（`NPU_EwCore`，SET_EWSHAPE `rs2[18:16]` 選模式）：

| 模式 | 輸出 | 用途 |
|---|---|---|
| 0 LUT | out = T[x][y]（64 KiB 表） | ADD / SUB / MUL / SQUARED_DIFFERENCE |
| 1 COPY | out = x（搭配運算元定址選列、輸出列距） | RESHAPE、TRANSPOSE (0,2,1,3) |
| 2 RSUM | 每列 int32 加總 | MEAN（除法和 round 由 CPU 照 reference 做） |
| 3 STAT | 每列 {Σ acc[max−x], max}（表 = exp0[256]、acc[256]）；同時用硬體算 GetReciprocal(sum)，{scale, shift, max} 存進內部列參數（LUTRAM，1024 列） | softmax 前半 |
| 4 OUT | clamp(RDivByPOT(SRDHM(scale, exp0[max−x]), shift) − 128)，每列參數取自內部列參數（SET_EWY rs2[17]）或 Y | softmax 後半 |
| 5 / 6 / 7 ARITH | g(v)，v = H0[x] + H1[y] / H0[x]·H1[y] / (H0[x] − H1[y])²；g(v) = #{t[j] ≤ v} − 128 | ADD、SUB / MUL / SQUARED_DIFFERENCE（每 cycle 8 個元素；寫 DDR 時受 OutWriter 每 cycle 1 word 限制為 4 個；參數 3 KiB） |

兩個運算元都先用 LOAD_A 放進 A buffer（`rs2[28:16]` 指定起始 word），每個運算元用 base / 列步長 / 欄步長描述，涵蓋 full、每列一個（row）、每欄一個（col）、scalar。表用 LOAD_A（`rs2[1]`，shape 256×256）寫進 16K×32 的查表 BRAM。ARITH 的參數（H0、H1 各 256 個 int32，255 個遞增門檻）也走同一條路（768 word，shape 3×1024），每個 lane 各存一份在 LUTRAM；driver 在 Prepare 從 op 的 256×256 表推出這三組數，對全部 65536 組輸入驗證完全相同才使用，否則照用查表。

Coherence：一段範圍不到 16 條 line 時逐條 clean / flush（約 40 cycle / line）；16 條以上改由 D-cache 自己把 512 個 set 走一遍（約 520 cycle 加上 dirty line 的寫回），只處理位址在範圍內的 line，結果和逐條做相同。NPU 與 CPU 之間沿用原本的 coherence 線，用位址低 2 bit 當 opcode（0 單條、1 設範圍終點、2 walk），所以 block design 不用改。

## 3. 指令（funct3 = 1）

| funct7 | 名稱 | rs1 | rs2 |
|---:|---|---|---|
| 00 | SET_SHAPE | M（1..1023） | `N<<16 \| K`（1..2048）；不合 buffer 回傳 `0xffff_fffd` |
| 01 | SET_QUANT | `act_max<<16 \| act_min<<8 \| out_zp` | [0] 統一 mult/shift、[1] zero-point 項、[2] 加 Q bias |
| 02 | SET_MULT | mult | shift |
| 03 | SET_ZP | oa（= −A zp） | ob（= −B zp） |
| 04 | SET_KCONST | K·oa·ob | — |
| 05 | SET_STRIDE | 下一個 load 的來源列距（0 = dense） | C 列距（0 = N） |
| 06 | SET_EWSHAPE | R（1..1023） | [15:0] C（1..2048）、[18:16] 模式（0..7）；不合回傳 `0xffff_fffd` |
| 07 / 08 | SET_EWX / SET_EWY | 運算元起始 A word | `{cstep[16], rstep[12:0]}`；SET_EWY [17] = 1：OUT 用上一個 STAT 算好的列參數，不讀 Y |
| 09 | PERF | 計數器編號 0..15（見 `NPU.v`「Performance counters」、`npu_final.h` `NPU_PC_*`），回傳該計數器 | [0] = 1：讀完後全部清零 |
| 10 | LOAD_A | A 位址 | [0] coherence、[1] 寫查表、[3] R bank（列修正項寫到 R 的第 512 列起；M ≤ 512）、[28:16] 起始 A word（寫查表時為起始表 word ÷ 4；128 = 只載 ARITH 門檻，表 word 512..766）；[2] async（A 或查表）、查表時 [4] 為 lane table set（ping-pong：載入一組時 EW 用另一組）、[5] 寫 A 時宣告只寫其他工作不用的 A word（不佔資源表的 A；背景 RUN 讀自己的區域，由 driver 保證不重疊）、查表時 [6]：寫到查表的任一個 slot（表 word 1024 s 起），同時也寫進 [4] 那組 lane table（用 word 的低 10 bit） |
| 11 | LOAD_B | B 位址 | [0] coherence、[1] = 1：K×N（k-major），0：N×K（n-major，FC filter）、[3] B bank、[4] CT slot 的 bit 1（drain behind：4 個 CT slot = {[4], [3]}）、[2] async（兩種排列都可：K×N 的欄和在 loader 內累加，不讀 CT）：載入一開始指令就完成，CPU 可以接著對另一個 bank 下 RUN；其他工作會等它做完，bus error 由下一個工作回報 |
| 12 | LOAD_Q | Q 位址 | [0] coherence、[1] = 1：只有 N 個 int32 bias、[3] Q half（drain behind 用，兩份 Q 交替） |
| 13 | RUN | C 位址 | [0] coherence（flush C）、[1] 第一個 K tile、[2] 最後一個 K tile（requant 並寫回）、[3] B bank、[4] drain behind：最後一個 K tile 的 drain 交給背景（C half [5]、Q half [5]、CT slot {[6], [3]}），指令在交接時就完成，下一個 tile 的 LOAD_B / LOAD_Q / RUN 可以接著下（只限另一個 half / CT slot，或寫另一個 R bank 的 LOAD_A；其他工作等 drain 寫完；drain 的 bus error 由下一個工作回報）、[7] 搭配 [4]：一樣在背景寫回，但指令等自己的 drain 寫完才完成（最後一塊用，計算仍和前一塊的寫回重疊）、[8] drain 讀的 R bank、[9] 搭配 [4]（不含 [7]），或沒有 [2]（K 切塊的中間塊，FFN K-split 用）：計算也放到背景，指令開始後就完成（STATUS bit 3 到交接為止）；不衝突的工作可同時進行（beside 的 EW_RUN、[5] 且寫另一個 R bank 的 LOAD_A、寫另一個 bank 的 LOAD_B） |
| 14 / 15 | CACHE_CLEAN / FLUSH | 位址 | bytes |
| 16 | EW_RUN | 輸出位址（列距同 SET_STRIDE rs2；RSUM 每列 4 bytes、STAT 8 bytes）；[3] = 1 時為 `列距(A words) << 16 \| 起始 A word` | [0] coherence、[2] 和 async LOAD_A 並行、[3] = 1：輸出寫回 A buffer（同 LOAD_A 的排列，可以就是本次的 X / Y 區域：每個 word 先讀後寫；不做 coherence，不和 async load 並行），給下一個 EW_RUN 當運算元（LayerNorm 融合）；ARITH 8 lanes，寫回 A 時每 cycle 2 words（8 bytes）；[4] = 1（RSUM）：每列紀錄的 word 0 改成「門檻 ≤ 列和的個數 − 128」（ARITH 門檻表；LayerNorm 的 MEAN 直接寫成列運算元）；[5] lane table set；[6] = 1：背景執行（開始後指令就完成；不衝突的 GEMM、載入可同時進行；輸出走自己的 OutWriter；錯誤由下一個工作或 SYNC 回報）；[9] = 1（搭配 [3]）：每列 C 個輸出 byte 的和另外寫進 EW core 的 row-sum RAM（列長 ≥ 64 bytes）；[10] = 1（RSUM 搭配 [4]）：列和改從 row-sum RAM 取（前一個帶 [9] 的 EW_RUN 的各列），不讀 A buffer（LayerNorm 的 MEAN） |
| 17 | SYNC | — | 等所有背景工作（async load、背景 RUN、背景寫回、背景 EW）做完；有未回報的 bus error 回 NPU_BUS |
| 18 | STATUS | — | 立即回傳 {背景 RUN, 背景 EW, 背景寫回, async load}（bit 3..0） |
| 19 | QDRAIN | — | 等佇列裡的指令都做完；回傳其中第一個錯誤（NPU_ERR / NPU_BUS）並清除，沒有錯誤回 0 |
| 1A | TCOPY | 查表 slot s（1..15） | 把 slot s 的表 word 1024 s + 0..767 複製到 lane table set [4]（H0、H1、門檻），[7] = 1 時只複製門檻（word 512..766）。在背景執行（指令開始後就完成），不經過 AXI；約 770 cycles。和它取代的 table LOAD_A 一樣，會等前面的載入做完再開始（之後用這組 table 的工作，例如不佔 A 的 beside EW_RUN，因此也排在那些載入之後），但後面的載入可以和它同時進行。查表模式（MD_LUT）的 EW_RUN 和其他 table 載入會等它做完 |

funct3 = 0 是 COMP（回傳 rs1 + rs2 + funct7）。

**指令佇列（funct3 = 3）**：同樣的指令改用 funct3 = 3 送出時，下列指令會放進 8 筆的佇列：設定指令（00–08）、不帶 [0] 的 LOAD_A / LOAD_B / LOAD_Q / RUN、不做 coherence 的 EW_RUN，以及 TCOPY。CPU 下一個 cycle 就能繼續（回傳 0），NPU 依序執行；佇列滿時 CPU 會等。
- 其他指令（funct3 = 3 送出的也一樣）會等佇列清空才執行，並照常回傳結果。
- 需要 D-cache 的工作（CLEAN、FLUSH、帶 [0] 的工作）一定直接執行，因為一致性埠只在 CPU 停在 NPU 指令上時運作（`dcache_coh_port.v`）。
- 佇列裡第一個錯誤會被記下來，之後排隊的指令全部丟棄。SYNC 會回報這個錯誤但不清除，QDRAIN 回報並清除。
- 排隊的 SET_SHAPE / SET_EWSHAPE 參數不合法時，不直接記成錯誤：它會讓下一個 job 在 S_PREP 被拒絕（NPU_ERR），記下的是那個 job 的錯誤。這樣錯誤暫存器不必經過 shape 檢查的乘法和比較（原本是 65 MHz 下最差的路徑）。
- funct3 = 2 維持原本「立即完成、回傳 0」的行為（`cfu.cc` 的 AXI write）。
- 直接指令經過指令暫存器，比原本晚 1 個 cycle 開始。

除了排進佇列的指令，CPU 都會等指令完成；軟體端見 `sw/project/npu_final.{h,cc}`（tiling 與 coherence 策略）、`fc_npu.cc`、`tflm_patches/.../batch_matmul.cc`。

## 4. 驗證

| testbench | 內容 |
|---|---|
| `sim/tb_pe.v` | PE（pack2 pair），全部 2^24 組 |
| `sim/tb_pe_array.v` | 陣列，多個 block 連續 |
| `sim/tb_ppu.v` | PPU 對 TFLM，20 萬組 |
| `sim/tb_gemm_core.v` | GemmCore 對 TFLM，含 split-K、backpressure |
| `sim/tb_tile_reader.v` | 2-D DMA，300 個隨機 tile（對齊、stride、padding），AXI latency 40 + 隨機 stall |
| `sim/tb_npu.v` | 整顆 NPU，CPU 指令介面，FC / BMM 對 TFLM reference kernel |
| `sim/tb_sm_recip.v` | NPU_SmRecip 對 4000 組向量（`sim/vectors/gen_recip_vectors.cc`：同一套步驟對 TFLM GetReciprocal 窮舉 1..2^31−1 全部相同） |
| `sim/tb_npu_ew.v` | EwCore 全部模式：隨機查表 / broadcast、TRANSPOSE 兩種走法、row sum、softmax 兩段（tb 內 64-bit 模型；參數由 CPU 給或由硬體倒數）、ARITH 三種 |
| `sim/tb_npu_fc.v` | 整層 FC 照 driver 的切法跑三次（同步 / async LOAD_B 雙 bank / 再加 drain behind），對 TFLM reference 比每個 byte，印出整層 cycle（`sim/vectors/gen_fc_vectors.cc`） |
| `sim/soc_sim/` | 真 CPU RTL + D-cache coherence（含 set walk）+ NPU，跑 `npu_final.cc` driver（`main_sim.cc` GEMM、`main_ew.cc` elementwise、`main_dm.cc` copy / transpose / row sum / softmax） |

執行指令寫在各 testbench 檔頭。

**已知限制**：EW_RUN 寫回 A 並帶 row terms（rs2[7]）時，若 ob ≠ 0，部分列長會算錯 row terms。例如 C = 40、41 錯誤，C = 32、48、64、125、128 正確（以 `tb_npu_ew` 的 `run_att` 改參數重現；ob = 0 時一律正確）。正式的 driver 只在 ob = 0 時使用這個功能（LayerNorm 的 `KeepOut` 清 R bank），ob ≠ 0 只出現在預設關閉的片上 attention（`ATTN_ON_CHIP`）。開啟它之前要先修正。

`tb_npu_ew` 的 att 案例原本會失敗，原因是 testbench 的參考路徑在設定 B 的列距之前就先 LOAD_B，不是硬體錯誤，已修正。
