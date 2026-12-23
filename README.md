# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### 執行前的設定：`project.mk`

`Platform/sw/project.mk` 不在 git 裡（模板的 `.gitignore` 就排除了它），clone 之後要先建立，`make run` 才能編譯。在 repo 根目錄執行：

```bash
cd Platform
cat > sw/project.mk <<'EOF'
MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
EOF
make prog && make run
```

沒有設定模型時，本專案的韌體無法編譯，會出現找不到 `tensorflow/lite/c/common.h` 的錯誤。

### 優化：跳過常數 attention（A+）

**問題**
在這個模型的 attention score 鏈（`MUL → ADD(mask) → ADD`）裡，int8 量化參數讓 score 的影響消失了：
- mask 運算元量化後恆為 127（SUB 的 scale 是 39.22），所以 attention_mask 實際上沒有作用。
- 8 層中有 6 層（第 0、2、3、5、6、7 層），score MUL 的輸出對任何輸入都飽和到 127，softmax 的輸入因此是常數。
- 所以這 6 層的 softmax 輸出每一列都相同。Q/K 投影、QK BatchMatMul 和 score 鏈完全不影響結果，PV 和輸出投影 FC 的每一列也都是同一列重複。

**修改內容**
1. **Prepare 階段的前處理**：對每個 attention block，把 score 鏈在所有可能的 score 值上都算一遍，確認輸出是否為常數。檢查通過、而且圖的結構符合（BMM → TRANSPOSE → RESHAPE → FC）才啟用。這個檢查只依賴模型的量化參數，與輸入無關。
2. **Eval 階段**：
   - Q/K 的 FC、QK BMM 和 score 鏈加入 skip set，不執行。
   - softmax、PV 和輸出投影 FC 都只算 1 列。
   - 再用 NPU EwCore 的 COPY 模式把這一列廣播到所有列。
3. **Fallback**：NPU 指令失敗時，改由 CPU 寫入完整的 softmax 輸出，PV 照原本流程執行。

**正確性**
這個跳過對任意輸入都在數學上等價，結果與原本逐位元相同，符合 SPEC 對動態跳過的規定。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。編譯時加 `-DATTN_CONST=0` 可以關閉這個優化。

**效果**
5 筆公開測資總時間從 1448 ms 降到 1198 ms，減少約 17%。

**修改的檔案**
`Platform/sw/project/attn_fuse.cc/.h`、`Platform/sw/project/fc_npu.cc/.h`、`Platform/sw/project/graph_fuse.cc`（`kMaxSkip` 從 16 調到 32）、`Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc`

### 優化：最後一層只算 [CLS] 列（C）

**問題**
分類頭只讀最後一層 encoder 輸出的第 0 列（op 353 的 STRIDED_SLICE 取 [CLS]）。從這裡往回看，最後一層 attention 之後的 op（輸出投影、殘差 ADD、LayerNorm、FFN 的 FC1 和 FC2）都是逐列計算，第 r 列只取決於輸入的第 r 列。所以其餘 124 列算出來也不會被讀到。助教在討論區允許「最後一層之後只算 CLS 列」。

**修改內容**
1. **Prepare 階段的前處理**：從 STRIDED_SLICE 往回走一遍圖，標出每個張量的讀取者需要哪些列（不需要、只需第 0 列、全部）。
   - 只有逐列計算的 op 會把「只需第 0 列」往前傳：FULLY_CONNECTED、ADD、SUB、MUL、SQUARED_DIFFERENCE、沿最後一軸的 MEAN。
   - RSQRT 只有在所屬的 LayerNorm 已融合，而且已證明它的輸入對任意輸入都在範圍內時才算（見下方正確性）。
   - 其他 op、子圖輸出、被多個 op 讀取的張量，都取讀取者需求的最大值。
   - 這個分析只看圖結構、張量 shape 和常數，與輸入無關。結果是 op 328–352 共 26 個張量只需要第 0 列；V 的 FC（op 322）仍要算全部列。
2. **Eval 階段**：輸出只需第 0 列的 kernel 只算 1 列。
   - 最後一層的 FC1、FC2：M 從 125 改成 1。
   - 最後一層的兩個融合 LayerNorm（含殘差 ADD）：只算第 0 列。
   - 最後一層常數 attention（A+）的輸出投影：不再廣播成 125 列，只寫第 0 列。

**正確性**
只算第 0 列的 kernel，寫出的第 0 列和原本逐位元相同。其餘列留著舊資料，但沒有任何 op 讀它們。唯一可能因舊資料讓 Invoke 失敗的 op 是 RSQRT（輸入低於 zero point 時 TFLM 會回報錯誤），所以只有在 Prepare 已證明 RSQRT 對任意輸入都不會失敗時，才讓「只需第 0 列」穿過它。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。編譯時加 `-DCLS_ROWS=0` 可以關閉這個優化。

**效果**
5 筆公開測資總時間從 1198 ms 降到 1129 ms，減少約 5.8%。

**修改的檔案**
`Platform/sw/project/cls_rows.cc/.h`（新增）、`Platform/sw/project/fc_npu.cc`、`Platform/sw/project/layer_norm_npu.cc/.h`、`Platform/sw/project/attn_fuse.cc`、`Platform/hw/sim/host_npu/build.sh`、`Platform/sw/project/elementwise_lut_host_build.sh`（host 驗證腳本加入 `cls_rows.cc`）

### 優化：attention mask 常數化

**問題**
attention_mask 進入模型後經過 `RESHAPE → CAST(float) → QUANTIZE(int8) → SUB(c1, q) → MUL(·, c2)`（op 0–4），成為 8 層 attention score 的加法 mask。QUANTIZE 一定會把結果截斷到 int8，所以不論 int32 輸入是多少，每個元素都只會是 256 個值之一。之後的 SUB、MUL 另一個運算元都是純量常數，所以每個輸出元素只取決於同位置的 QUANTIZE 輸出。

**修改內容**
1. **Prepare 階段的前處理**：
   - 用 SUB、MUL 自己的查表（和 TFLM 逐位元相同）把 QUANTIZE 可能輸出的 256 個值全部算過。這個模型的結果全部是 127，所以 mask 張量對任意輸入都是全 127。
   - 只餵給這條鏈的 CAST、RESHAPE 也一起標為可跳過。
   - 常數 attention（A+）那 6 層的 softmax 輸入列因此也是常數，機率列改在 Prepare 時算好。
2. **Eval 階段**：
   - op 0（RESHAPE）直接把 mask 張量寫成 127，op 1–4 跳過。CAST 和 QUANTIZE 改用包裝過的 TFLM kernel，讓它們能被跳過。
   - A+ 直接使用 Prepare 時算好的機率列。

**正確性**
256 個可能的 QUANTIZE 輸出全部窮舉過，結果相同，所以對任意 attention_mask 都和原本逐位元相同。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。編譯時加 `-DMASK_CONST=0` 可以關閉這個優化。

**效果**
5 筆公開測資總時間從 1129 ms 降到 1119 ms。

**修改的檔案**
`Platform/sw/project/mask_const.cc/.h`（新增）、`Platform/sw/project/attn_fuse.cc`、`Platform/sw/project/data_move_npu.cc`、`Platform/sw/project/fc_npu.cc`、`Platform/sw/project/tflm_ops.cc`、`Platform/sw/tflm_patches/tensorflow/lite/micro/micro_mutable_op_resolver.h`（`AddCast`、`AddQuantize` 可傳入自訂 registration）、兩個 host 驗證腳本加入 `mask_const.cc`

### 優化：FFN Down 依 K 切塊，A 用乒乓緩衝（K-split）

**問題**
FFN Down 的 FC 是 125×2048×512，A（輸入）有 250 KiB，NPU 的 A buffer 只有 128 KiB 放不下。原本把 M 切成 64 + 61 列分兩批算：
- 載入每批 A 時，陣列只能空等。
- 1 MiB 的權重因為分兩批而讀了兩次。

**修改內容**
1. **Prepare 階段的前處理**：找出 FFN Up → Down 的 FC 配對（Up 的輸出只給 Down 讀），共 7 組（最後一層只算 [CLS] 列，維持原本流程）。把 Down 的權重重排成每個 K 塊連續存放，讓 DMA 用長 burst 讀取。
2. **Eval 階段**：
   - M=125 不切，改切 K（每塊 256）和 N（每組 128），權重只讀一次。
   - A buffer 分成 4 區，第 k 塊放在第 k%4 區；K 依來回（zigzag）順序走，轉折處的 A 不必重載。
   - 陣列算第 g 塊時，同時載入第 g+1 塊的 B 和第 g+2 塊的 A。
   - FFN Up 直接寫出 Down 需要的 K 塊排列（沿用既有的 `c_split` 輸出），不必另外搬一次。
   - A 的 zero point 項 `oa·ΣB` 在 Prepare 時併入 bias（這個模型所有 FC 權重的 zero point 都是 0），所以切開 K 也不用硬體的 zero point 項。
3. **RTL**：`NPU.v` 原本只有「做完要寫出 C」的 RUN 能在背景執行，現在 K 切塊的中間塊（只累加、不寫出，RUN 的 rs2[9] 設、rs2[2] 不設）也可以，CPU 才能在陣列計算時下載入命令。
4. **Fallback**：NPU 指令失敗時，把 A 還原成 TFLM 的排列，交回原本的 kernel 計算。

**正確性**
host 模型上 5 筆公開測資的輸出，和關閉 K-split 時逐 byte 相同；另外 40 筆隨機與邊界輸入和純 TFLM kernel 逐位元相同；故意注入 NPU 失敗時 fallback 結果也正確。用真實 driver 命令在 RTL 上跑一層 FFN Up → Down，8 MiB 記憶體和預期零差異。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。post-route WNS +0.390 ns。編譯時加 `-DFFN_KSPLIT=0` 可以關閉這個優化（需搭配新的 bitstream；加上後面的「最後一塊的寫回也放到背景」之後，配舊 bitstream 會算錯）。

**效果**
5 筆公開測資總時間從 1119 ms 降到 1089 ms，減少約 2.7%。

**修改的檔案**
`Platform/sw/project/ffn_ksplit.cc/.h`（新增）、`Platform/sw/project/npu_final.cc/.h`（`GemmKSplit`）、`Platform/sw/project/fc_npu.cc`、`Platform/sw/app/tflm_runner.cc`（`PROJECT_DIAG` 印 `ksplit_plans`、`ksplit_runs`）、`Platform/hw/srcs/NPU.v`、`Platform/hw/srcs/README.md`、`Platform/hw/sim/host_npu/npu_model.cc`（支援 K 切開的 RUN 與故障注入）、`Platform/hw/sim/host_npu/host_ln.cc`、兩個 host 驗證腳本加入 `ffn_ksplit.cc`

### 優化：GEMM 換 block 時不再空等一拍

**問題**
NPU 的 GEMM 以 16×16 的權重 block 為單位計算。下一個 block 的權重在目前 block 計算時就已預載到 PE 的影子暫存器，但串流 FSM 每算完一個 block 的最後一列，都要先回到 ST_WAIT 一拍，才能接手下一個 block。M=125 的 GEMM 每個 block 因此多花 1 拍，例如每層 FFN Up 有 4096 個 block。

**修改內容**
`NPU_GemmSeq.v`：最後一列時，如果下一個 block 的權重已經預載完成（PL_FULL），就直接接上，下一拍從第 0 列開始。權重還沒好時照舊回 ST_WAIT。M 較小（約 41 以下）時預載本來就來不及，會自動走原本的路徑。

**正確性**
用真實 driver 錄下的 FFN Up → Down 命令，在 5 種 AXI 停頓與命令間隔下跑 RTL，修改前後的 8 MiB 記憶體都和預期零差異。`tb_gemm_core`、`tb_npu_fc`、`tb_npu` 全部通過。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。post-route WNS +0.254 ns。

**效果**
5 筆公開測資總時間從 1089 ms 降到 1084 ms（70.83 M → 70.48 M cycles，每筆約少 70k cycles）。

**修改的檔案**
`Platform/hw/srcs/NPU_GemmSeq.v`

### 優化：attention tail 的命令程式改在 Prepare 建好

**問題**
attention 的 score 鏈與 softmax（attention tail）會在 V 的 FC 背景執行，它的命令程式由 `BuildTail` 產生。原本是在第一次 Invoke 的 Eval 裡才建，所以第 0 筆推論每個 attention tail 多花約 7–8 萬 cycles，而且這段時間 NPU 閒著。逐 op profile（新增的 `TAILPROF` 計數）顯示，tail 的 EW 工作和 V 的 FC 其實已完全重疊，多出的時間全是建程式。

**修改內容**
`attn_fuse.cc/.h`：新增 `AttnTailPrepare`，在 FC 的 Prepare（`fc_npu.cc`，緊接在 `AttnConstPrepare` 之後）就對每條鏈呼叫 `BuildTail`。Eval 只負責重播；程式沒建成時照舊走原本的路徑。
`op_profiler.cc/.h`：NPU 計數器改為印出所有 ≥ 20000 cycles 的 op（最多 128 個），不再只印前幾名。`OP_PROFILE` 版本另外印出 attention tail 的分段時間（`TAILPROF`）。

**正確性**
host 模型上 5 筆公開測資的輸出和修改前逐 byte 相同，40 筆隨機輸入和 TFLM 參考實作逐 byte 相同，在 FC 背景執行的 attention tail 仍是 10 個。上板 5 筆公開測資全部 PASS。

**效果**
第 0 筆從 14.20 M 降到 14.08 M cycles。5 筆總時間從 1084 ms 降到 1082 ms（70.48 M → 70.35 M cycles）。

**修改的檔案**
`Platform/sw/project/attn_fuse.cc/.h`、`Platform/sw/project/fc_npu.cc`、`Platform/sw/app/op_profiler.cc/.h`、`Platform/sw/app/tflm_runner.cc`

### 優化：LayerNorm 的列和留在 NPU 上（不再回讀 A buffer）

**問題**
LayerNorm 在 NPU 上以 EW 步驟串成管線：residual ADD → MEAN → SQD → MEAN → …。兩個 MEAN 都要把前一步剛寫進 A buffer 的整塊資料再讀一次來求列和，每個 chunk 多花約 4k cycles，而這些和其實在寫入時就能算出來。

**修改內容**
`NPU.v`、`NPU_EwCore.v`：EW_RUN 寫回 A buffer 時，寫入端原本就為 attention 的 row term 計算每列的和；新增 rs2[9]，把這個和存進 EW core 的 row-sum RAM（1024 × 20 bit，1 個 RAMB18）。RSUM 搭配門檻（rs2[4]）再帶 rs2[10] 時，直接從這個 RAM 取列和送進門檻搜尋，不讀 A buffer（每列約 12 cycles）。下一個 EW_RUN 會等列和寫完才開始。
`layer_norm_npu.cc`：residual ADD 與 SQD 帶 `NPU_EW_RSUMS`，後面的兩個 MEAN 帶 `NPU_EW_FROMRS`（列長 ≥ 64 才使用；`LN_FUSE_RSUM=0` 可關閉）。`npu_final.h` 新增這兩個旗標，host 模型 `npu_model.cc` 也加入 row-sum RAM。

**正確性**
`tb_npu_ew` 新增 5 個案例（R = 1、5、63、125，C = 64、77、512、2048，含列距 padding 與 20% AXI 停頓），全部 0 錯誤；舊 RTL 跑同樣案例會出錯，確認測得到新路徑。`tb_npu`、`tb_npu_fc`、`tb_gemm_core` 全部通過（`tb_npu_ew` 的 att 案例新舊 RTL 一樣失敗，是原本就有的問題）。host 模型上 5 筆公開測資的輸出和修改前逐 byte 相同，90 筆隨機輸入和 TFLM 參考實作逐 byte 相同；故意改錯存下的列和，輸出就會錯。上板 5 筆公開測資全部 PASS，post-route WNS +0.179 ns，BRAM 122/135。

**效果**
用 driver 錄下的 LayerNorm 命令在 RTL 上重放，每個 LN 從 103.5k 降到 101.5k cycles。上板 5 筆總時間從 1082 ms 降到 1076 ms（70.35 M → 69.97 M cycles）。

另外試過兩種調整 chunk 的作法，在 RTL 重放上都沒有變快，所以沒有採用：把第一個或最後一個 chunk 縮小（18 種切法全都比平均切慢），以及跳過 table 中已經相同的部分（每個 LN 只能少讀約 4.7% 的 table）。原因是 LayerNorm 被 AXI 的總讀取量卡住。

**修改的檔案**
`Platform/hw/srcs/NPU.v`、`Platform/hw/srcs/NPU_EwCore.v`、`Platform/hw/srcs/README.md`、`Platform/hw/sim/tb_npu_ew.v`、`Platform/hw/sim/host_npu/npu_model.cc`、`Platform/sw/project/layer_norm_npu.cc`、`Platform/sw/project/npu_final.h`

### 優化：常數 attention 層的 LayerNorm 直接讀常數列（省掉 Broadcast）

**問題**
「跳過常數 attention」（A+）在 attention 輸出每一列都相同時，只算一列，再用 Broadcast 把這一列複製成整個 M × N 張量寫回 DDR。這個張量只被後面 LayerNorm 的 residual ADD 讀一次。在 RTL 重放上，這個 Broadcast 每次花約 22k cycles。

**修改內容**
`attn_fuse.cc/.h`：Prepare 時，如果常數 attention 的輸出只被一個 LayerNorm 讀（`OnlyReadBy`），LayerNorm 會用 `AttnConstClaim` 認領它。認領後，Eval 只記下那一列（`AttnConstRow`），不做 Broadcast。如果 LayerNorm 最後沒有用到這一列，`AttnConstMaterialize` 會補做 Broadcast；做不了時改用 CPU 複製。`ATTN_CONST_ROW=0` 可關閉這個優化。
`layer_norm_npu.cc`：管線版 LayerNorm 新增 row 模式，把這一列只載入一次到 A buffer。之後每個 chunk 的 residual ADD 都以列距 0 讀這一列，不再從 DDR 讀整個張量。

**正確性**
- host 模型：5 筆公開測資的輸出和修改前逐 byte 相同；50 筆加 40 筆隨機輸入也和 TFLM 參考實作逐 byte 相同。
- 把沒寫出的張量故意填成 0x5a，輸出不變，確認它真的沒被讀到。
- 強制走補做 Broadcast 的路徑，輸出也相同。

**效果**
在 RTL 重放上，受影響的 LayerNorm 從約 101.5k 降到 90.3k cycles，再加上省掉的 Broadcast（約 22k cycles）。估計 5 筆總共省約 13 ms。這個優化和下一節的「LayerNorm 的輸出留在 A buffer」一起上板量測，結果寫在下一節。上板 5 筆公開測資全部 PASS。

**修改的檔案**
`Platform/sw/project/attn_fuse.cc/.h`、`Platform/sw/project/layer_norm_npu.cc`

### 優化：LayerNorm 的輸出留在 A buffer 給下一個 FC 用

**問題**
LayerNorm 的輸出 y 寫回 DDR 後，下一個 FC（Q/K/V 或 FFN Up）又用 LOAD_A 把同一份 y 讀回 A buffer。每個邊界大約多花 26k cycles，每筆推論有 15 個這樣的邊界。

**修改內容**
`layer_norm_npu.cc`：新增 keep 模式。條件是：管線版 LayerNorm、下一個 node 是讀 y 的 FULLY_CONNECTED，而且 A buffer 放得下。在這個模式下，每個 chunk 的最後一步直接把 y 寫進 A buffer 的固定位置（word 0 起，列距 C/16），排成 FC 會用的格式。LayerNorm 結束後（`KeepOut`）做兩件事：
- 用一個 C=16 的 EW COPY 帶 RTERM，把 R bank 0 清成 0，因為 FC 的 ob=0，row term 必須是 0。
- 用背景 EW COPY 把 y 從 A 寫回 DDR，給後面的 residual 用。

接著設定 `g_aload`，讓 FC 跳過 LOAD_A，直接使用 A 裡的 y。
`npu_final.cc/.h`：新增 `g_bgout` / `BgOutWait`。下一個 LOAD_A 會先等背景 COPY 寫完（`NoteCmd`），因為它要覆寫 A。LayerNorm 開始時和 FC 走 CPU 路徑前，也會先等 COPY 寫完。
`fc_npu.cc`：走 CPU 參考實作前先呼叫 `BgOutWait`。
`LN_KEEP=0` 可關閉這個優化。

**正確性**
- host 模型：5 筆公開測資的輸出和修改前逐 byte 相同；50 筆加 40 筆隨機輸入也和 TFLM 參考實作逐 byte 相同。重用 A buffer 的次數從 10 增加到 85。
- host 模型不模擬 R bank，也不模擬背景執行的時序，所以另外用 RTL co-sim 檢查。做法是：先故意把 R bank 0 寫成非零，然後跑 KeepOut 序列，再跑一個重用 A 的 FC（125 × 512 × 512，oa ≠ 0），最後比對整個 8 MiB 記憶體。
  - 無停頓、20% 停頓、40% AXI 停頓下都是 0 byte 不同。
  - 拿掉清 R bank 那一步，就會有 39,089 byte 不同，確認這個測試抓得到錯誤。

**效果**
在 RTL 重放上，LN2 + FFN Up 從 645.2k 降到 619.2k cycles，LN3 + 下一層的 FC 從 411.6k 降到 385.2k cycles。背景 COPY 完全被 GEMM 蓋住，拿掉 COPY 的時間也幾乎一樣。上板時和上一節的「常數 attention 層省掉 Broadcast」一起量測：5 筆總時間從 1076 ms 降到 1052 ms（69.97 M → 68.38 M cycles，每筆約 13.68 M cycles），5 筆公開測資全部 PASS。省下 1.59 M cycles，比兩者重放估計的總和（約 33–43 ms）少。

**修改的檔案**
`Platform/sw/project/layer_norm_npu.cc`、`Platform/sw/project/npu_final.cc/.h`、`Platform/sw/project/fc_npu.cc`

### 優化：NPU 命令佇列，並略過重複的設定命令

**問題**
新的 OP_PROFILE 顯示，各個大 op 裡 NPU 閒置的時間合計約 1.37 M cycles，約佔每筆推論的 10%。這段時間 NPU 在等 CPU：CPU 每次都要等 job 做完，才開始執行 driver 程式碼、算出下一組命令，平均每個命令讓 NPU 空等約 100 cycles（CFU 指令本身只要 3–4 cycles）。另外，命令 trace 顯示有 36% 的命令是參數和上一次完全相同的設定命令。

**修改內容**
`npu_final.h/.cc`：NPU_CMD 會記住每種設定命令（SET_SHAPE … SET_EWY）上一次的參數和回傳值，參數相同就不送，直接回傳記下的結果。這樣做是安全的，原因有兩個：
- 這些暫存器只會被設定命令和 reset 寫入（`NPU.v`「Settings」）。
- 回傳的錯誤碼只由參數決定；shape 不合法時，後面的 job 一樣會回報 NPU_ERR。

`-DNPU_CFG_SKIP=0` 可關閉。

`NPU.v`：新增命令佇列（funct3 = 3，原本 16 筆，後來改成 8 筆，見下一節）。設定命令、不帶 coherence 的 LOAD_A / B / Q / RUN，以及不做 coherence 的 EW_RUN 會排進佇列，CPU 下一個 cycle 就能繼續執行；佇列滿時 CPU 才會等。
- 其他命令會等佇列清空才直接執行：CLEAN、FLUSH、帶 coherence 的 job，以及 PERF / STATUS / SYNC。D-cache 一致性埠只在 CPU 停在 NPU 指令上時才能運作（`dcache_coh_port.v`），所以這類命令不能讓 CPU 先跑走。
- 錯誤處理：佇列裡的第一個錯誤會被記下來，之後排隊的命令全部丟棄。SYNC 會回報這個錯誤但不清除，新增的 QDRAIN（0x19）回報並清除。排隊的 shape 命令不合法時，由下一個 job 回報 NPU_ERR。
- 介面：funct3 = 2 維持原本的行為；CFU 和 AXI 的 port 都沒有改。直接命令改經過命令暫存器，比原本晚 1 個 cycle 開始。

driver 端新增 `QBegin` / `QEnd`，在 GemmBatch（沒有 pump 時）、GemmKSplit 和 LayerNorm 的 RunProg 內開啟佇列：
- 這些區段裡 CPU 不讀寫 NPU 的資料，cache 維護都在區段開始前完成。
- 失敗時讓 A / B 的重用紀錄失效，改走原本的 CPU fallback。
- LayerNorm 在第一次寫 y 之前會 drain 一次，保留「寫 y 之前出錯就改走 CPU」的語意。
- 佇列出錯時（`JobsFailed`），driver 會先等背景 job 做完，並清掉設定命令的紀錄（NPU 裡的設定可能已和紀錄不同）。LayerNorm 輸出留在 A 時，背景 COPY 的錯誤會讓下一個 FC 改走 CPU，不會被其他 job 的 SYNC 吃掉。

`-DNPU_QUEUE=0` 可關閉。

**正確性**
- RTL：`tb_npu`、`tb_npu_fc`、`tb_npu_ew` 全部通過（`tb_npu` 的 PERF 計分板改成考慮多出的 1 個 cycle）。
- 真實 trace 重放：把 3 組 driver 錄下的命令 trace（FFN Down 的兩種排程、LayerNorm 輸出留在 A）全部改用 funct3 = 3，在 RTL 上重放、比對整個 8 MiB 記憶體：
  - 無停頓、20%、30%、40% AXI 停頓，以及命令之間加入 CPU 時間的情況下，都是 0 byte 不同。
  - 佇列實際會被塞滿到 16 筆，所以佇列滿時讓 CPU 等待的路徑也有測到。
  - 錯誤注入：不合法的 shape 會由 SYNC 和 QDRAIN 回報 NPU_ERR，之後排隊的 LOAD_A 被丟棄、沒有任何讀取；再呼叫一次 QDRAIN 則回 0。
- 錯誤恢復（host 模型，`host_qerr.cc`）：讓同一個 GEMM 在第 1 到第 40 個排隊命令分別失敗，接著重跑一次；40 種情況重跑的輸出都和參考相同。
- host 模型：
  - 加入佇列語意後，5 筆公開測資的輸出和修改前逐 byte 相同，90 筆隨機輸入也和 TFLM 參考實作逐 byte 相同，關閉佇列時也一樣。
  - NPU 命令數從 44,499 降到 28,382，其中 85% 走佇列。
- 上板：5 筆公開測資全部 PASS，post-route WNS +0.090 ns。最差的路徑是 SET_SHAPE 的合法性檢查 → 32-bit 回傳值 → 佇列錯誤暫存器，後續已改成 2-bit 錯誤碼並繞開這條路徑（需重新 implementation 確認）。

**效果**
RTL 模擬中，命令之間加入 100 cycles 的 CPU 時間後，佇列幾乎能把這段時間全部蓋掉：FFN Down 的 trace 從 1,122k 降到 1,097k cycles，沒有 CPU 時間時是 1,096k。

上板 5 筆總時間從 1052 ms 降到 1043 ms（68.38 M → 67.84 M cycles），每筆約省 107k cycles，比 profile 量到的閒置時間少很多。剩下的閒置主要不在這三個區段裡，要再用 OP_PROFILE 確認。

**修改的檔案**
`Platform/hw/srcs/NPU.v`、`Platform/hw/srcs/README.md`、`Platform/hw/sim/tb_npu.v`、`Platform/hw/sim/host_npu/npu_model.cc`、`Platform/hw/sim/host_npu/host_ln.cc`、`Platform/sw/project/npu_final.h/.cc`、`Platform/sw/project/layer_norm_npu.cc`

### 優化：一般 GEMM 的 RUN 改在背景計算，重用 A 時不再 clean A；LayerNorm 排程重新搜尋

**問題**
- 沒有 pump 的 GemmBatch 裡，RUN 要等計算做完，下一個 tile 的 LOAD_Q 才能開始。開了命令佇列後，佇列裡的命令一樣要排在 RUN 後面等。
- FC 判斷可以重用 A buffer 裡的輸入（不必 LOAD_A）之前，就已經對整個 A 做了 CacheClean。
- LayerNorm 的分塊（42 / 42 / 41）和預載位置是在舊資料流下選的。之後改了 row sum 重用、只讀一列、輸出留在 A、背景 COPY、命令佇列，最佳排程可能已經改變。

**修改內容**
`npu_final.cc`：
- GemmBatch 除了最後一個 RUN，其他 RUN 都加 `NPU_RUN_BG`。和 pump 模式送出的命令序列相同。RUN 讀的 A 和 B bank 由 NPU 的資源表保護，下一個 M chunk 的 LOAD_A、寫同一個 B bank 的 LOAD_B 都會等它；只有寫另一個 Q half 的 LOAD_Q 能和計算重疊。`-DNPU_GEMM_BG=0` 可關閉。
- 重用 A 的判斷移到 cache 維護之前，重用時不 clean A（這次 GEMM 不從記憶體讀 A）。

`layer_norm_npu.cc`：新增排程參數 `LN_RC`（每個 chunk 的列數）和 `LN_AT_*`（下一個 chunk 的輸入在第幾步載入），預設值就是原本的排程。host 模型加 `-DLN_KNOBS` 時改從環境變數讀，用來搜尋。

**搜尋方法**
- host 模型新增 `NPU_TRACE_ALL=<dir>`：把每次 LN / FC / ATTN 呼叫的命令依序各存一個檔；`HOST_SAMPLES=n` 只跑前 n 筆。
- 每個候選排程先在 host 跑一筆，確認輸出和原本逐 byte 相同；再把 17 個 LN 各自連同後面的 FC，以佇列模式（命令間隔 30 cycles）在 RTL 上重放，加總 cycles。

**結果**
LayerNorm 排程：原本的排程已經是最好的，所以預設值不變。

| 候選 | 17 個 LN + 後面的 FC（cycles） |
|---|---:|
| 原本（rc = 42，a 在第 0、2 步，b 在最後一步） | 6,174,904 |
| b 在第 4 / 5 / 7 / 8 步 | 6,174,793 – 6,174,904 |
| b 在第 1 / 3 步 | 約 +30k |
| a 的兩半在其他步 | +15k – +62k |
| rc = 32 / 25 / 21（4 / 5 / 6 塊） | +34k / +79k / +123k |
| 所有 table 載入都不算時間（上限） | 5,987,922（−187k） |

- 兩個載入排在同一步時，其中一個不會被送出，輸出就錯了（b 在第 2 步）；搜尋裡有驗證到這種情況。
- 最後一列是 EW table 完全不用載入時的上限：每筆約省 187k cycles，5 筆約 14 ms。要拿到這部分，需要把 table 留在晶片上（RTL 改動）。

背景 RUN：一筆推論的 32 個 FC 各自在 RTL 上重放，合計 9,999,386 → 9,960,676 cycles，每筆省約 39k cycles，5 筆約 3 ms。重用 A 時不 clean：每筆 17 次，每次約 520 cycles 的 set walk，5 筆估計約 0.7 ms。

**正確性**
- host 模型：5 筆公開測資和修改前逐 byte 相同，90 筆隨機輸入和 TFLM 參考逐 byte 相同；錯誤恢復測試（`host_qerr.cc`）通過。
- RTL：用 driver 錄下的 FFN Up → Down 命令（兩種排程），在 4% 和 30% AXI 停頓、命令間隔 0 和 60 cycles 下重放，8 MiB 記憶體和預期 0 byte 不同。

**修改的檔案**
`Platform/sw/project/npu_final.h/.cc`、`Platform/sw/project/layer_norm_npu.cc`、`Platform/sw/project/fc_npu.cc`（host 模型的 FC trace 標記）、`Platform/hw/sim/host_npu/npu_model.cc`、`Platform/hw/sim/host_npu/host_ln.cc`

### 時序：命令佇列由 16 筆改為 8 筆

**問題**
加入「佇列錯誤碼改 2 bit」的修正後，NPU 的路徑已經不在最差的前 10 條裡，但 placement 跟著改變，CPU 內部一條路徑（dcache FSM → tag RAM → hit → stall → 前端指令佇列的 CE）變成 WNS −0.064 ns（2 個 endpoint）。這條路徑完全在 CPU 內，不經過 NPU 的訊號；build 腳本不能改。

**修改內容**
`NPU.v`：佇列深度改為 8 筆（`QB = 3`），減少 NPU 的邏輯，讓 placement 改變。

**效果**
RTL 重放：FFN Up → Down 的 cycles 和 16 筆完全相同（1,092,040 / 1,228,616）。17 個 LN 加上後面的 FC，每筆多 256–496 cycles，可以忽略。`tb_npu`、`tb_npu_ew`、FFN 重放、錯誤注入全部通過。

post-route WNS +0.157 ns（0 個違例，WHS +0.011 ns）；CPU 那條路徑變成 +0.295 ns。上板 5 筆公開測資全部 PASS，總時間 1038 ms（67,502,694 cycles）。

上一節的背景 RUN 和略過 clean A 已上板（搭配 16 筆、2 bit 錯誤碼的 bitstream）：5 筆 1038 ms（67.50 M cycles），5/5 PASS，但該 bitstream 的 WNS 是 −0.064 ns，不能使用。

### 優化：CPU 時脈 65 MHz → 80 MHz（時序修正）

**問題**
CPU 與 NPU 共用同一個時脈（`platform_config.h` 的 `PLATFORM_CLOCK_HZ`）。FC 在 16×16 陣列上已是運算瓶頸（每筆約 9.3M cycles 中大部分在算），所以 cycle 數很難再大幅下降，總時間主要由時脈決定。原本 65 MHz 的 WNS 只有 +0.219 ns，最長路徑都在 CPU：D-cache 的 tag 查表 → hit → stall／寫入致能、EX 的 forwarding → 分支判斷 → redirect、以及 NPU 的幾條控制路徑。

**修改內容**（只改 RTL，未動 `build_SoC.tcl`、`.xdc`、AXI 介面、記憶體映射或 mcycle 計數）
- `Register.v`：寫入改為正緣，加讀寫 bypass；`RAS.v`：stack 更新不再等 flush 判斷。
- `Exec.v`、`Backend_top.v`：forwarding 的選擇訊號提前一拍、由暫存器輸出（依下一拍 MEM／WB／EX 的內容算好）。模擬時另外保留原本的 `ForwardUnit` 逐拍比對，沒有出現不一致。
- `Fetch_ctrl.v`、`I_bus.v`、`icache_plus.v`、`Frontend_top.v`：PC 前進改用不含 flush 的 ready 訊號；`Inst_buf.v`、`lB_queue.v`：almost-full 門檻與 RAM 寫入移出 flush 的優先順序。
- `dcache_pro.v`、`dcache_coh_port.v`：狀態機 one-hot、walk／coherence 的選擇訊號改為獨立暫存器；tag RAM（`tag_block18b.v`）拆成兩個 256 筆，兩半各自比對後再依 index[8] 選；load 資料的 way 選擇複製四份。
- `DistributedRAM.v`、`SDPBRAMD.v`（新參數 `WR_DELAY`）：D-cache 的 valid／dirty 位元與資料 RAM 的寫入延後一拍，同一拍讀到該位址時直接 bypass 成待寫資料，讀到的值與原本完全相同。
- 85 MHz（CPU 管線化）：`dcache_pro.v` 加 `LOOKUP` 狀態，hit／miss 改由前一拍存下的 tag 比對結果決定（load 仍在請求後一拍回應）；`MEM.v` 的 confirmed hit 晚一拍；`Backend_top.v`、`PipelineCtrl.v` 的 EX redirect 經暫存器送到前端（mispredict 多 1 cycle）；`Exec.v` 的一拍運算單元改用當拍的 forwarding 值。
- 90 MHz：`data_block32B.v` 讀出 word 的選擇改用讀取那一拍存下的 offset；`dcache_pro.v` 的 range walk 範圍比較改成只比 tag（index 部分由暫存器提前算好，模擬時逐拍核對）。
- 95 MHz：`ALU_top.v` 改成單一加減法 carry chain（原本 SUB／SLT 先另用一條 carry chain 算 −b；與舊 ALU 對 320 萬組輸入逐一比對相同）；`BTB.sv` 的更新晚一拍寫入；`Backend_top.v` 的 `ID_clear` 改用不含 flush 的 RAS 預測（結果相同）。NPU：EW 每個 lane 的表格寫入再存一拍、EW 的 FIFO 數量／空間檢查／遮罩 byte／last 旗標改為暫存器、A buffer 的位址加一移到選擇之前、vector writer 的 burst 長度由暫存器提供、直接執行命令的完成晚一拍。每一項都有模擬時的逐拍比對。
- 100 MHz：`Exec.v`、`Backend_top.v` 的 MUL／DIV 運算元改用不經 hold mux 的 forwarding 值（只在第一個 EX cycle 取值，兩者相同）；EW softmax 的乘法改成 stage 2 存運算元、stage 3 相乘（latency 不變）；EW 下一個 X 位址改成三個候選值先算好再選。
- `NPU.v`：LUT 寫入資料暫存器加 `max_fanout`；佇列中的 SET_SHAPE 檢查分兩拍做（範圍檢查先存起來，乘法改用存好的 m_r／kb_r／nb_r；排入佇列的 SET_SHAPE 不多花 cycle，直接執行的 SET_SHAPE 晚兩拍回應）。`NPU_EwCore.v`：reduction 的最大值改由暫存過的部分最大值算出。

**正確性**
用 `Platform/hw/sim/soc_sim`（完整 CPU＋NPU RTL，iverilog）跑 FC／BMM、EW、資料搬移的測試，全部 PASS。上板 5 筆公開測資全部 PASS（Total FAIL: 0）。

**效果**
| 時脈 | Cycles（5 筆） | 時間 |
|---|---|---|
| 65 MHz（修改前） | 70,024,950 | 1077 ms |
| 80 MHz | 70,804,224 | 885 ms |
| 80 MHz，合併常數列 LN 與 LN 輸出留在 A buffer 之後 | 68,901,937 | 861 ms |
| 80 MHz，再合併命令佇列與背景 RUN（ffn-ksplit）之後 | 67,986,884 | 849 ms |
| 85 MHz，CPU 管線化（D-cache LOOKUP、redirect 暫存） | 68,317,323 | 803 ms |
| 90 MHz，D-cache 讀資料與 range walk 的路徑 | 68,518,670 | 761 ms |
| 90 MHz，合併 K20／2048 words C，SET_SHAPE 兩拍、tile reader 暫存、range walk pipeline | 60,443,567 | 671 ms |
| 95 MHz，ALU 單一 carry chain、BTB／EW／vector writer／命令完成的暫存 | 60,554,718 | 637 ms |
| 100 MHz，乘法器運算元、softmax 乘法 pipeline、EW 下一個 X 位址 | 60,995,045 | 609 ms |
| 100 MHz，FFN Down 最後一塊的寫回放到背景（下一節） | 60,439,039 | 604 ms |
| 100 MHz，FC / BATCH_MATMUL 的 job 只算一次（最後一節） | 59,167,822 | 591 ms |

時脈提高後 DDR（MIG 81.25 MHz）相對變慢，cycle 數多約 1.1%，總時間減少約 18%。合併 ffn-ksplit 並修正 row terms 的 padding 後，80 MHz 的 post-route WNS：Vivado 2024.1 為 +0.422 ns，Vivado 2024.2 為 +0.281 ns（TNS 都是 0）；上板 5/5 PASS，67,989,427 cycles，849 ms。同一版本重新建置的結果完全一樣。CPU 管線化後改為 85 MHz：post-route WNS Vivado 2024.1 +0.071 ns、2024.2 +0.113 ns（TNS 都是 0）；上板 5/5 PASS，68,317,323 cycles，803 ms。再縮短 D-cache 的兩條路徑後改為 90 MHz：post-route WNS Vivado 2024.1 +0.045 ns、2024.2 +0.069 ns（TNS 都是 0）；兩個版本的 bitstream 上板都 5/5 PASS，68,518,670 cycles，761 ms。合併 K20 與 2048 words C 之後 90 MHz 不過（2024.1 −0.729 ns），SET_SHAPE 檢查改回兩拍、tile reader 的 burst 長度與 credit 改由暫存器提供、D-cache range walk 的掃描 pipeline 化之後：post-route WNS Vivado 2024.1 +0.157 ns、2024.2 +0.167 ns（TNS 都是 0）；兩個版本的 bitstream 上板都 5/5 PASS，60,443,567 cycles，671 ms。再縮短 CPU 的 EX（ALU）與 NPU 的 EW、vector writer、命令完成等路徑後改為 95 MHz：post-route WNS Vivado 2024.1 +0.095 ns、2024.2 +0.118 ns（TNS 都是 0，WHS +0.006 ns）；兩個版本的 bitstream 上板都 5/5 PASS，60,554,718 cycles，637 ms；另外 15 筆非公開輸入也全部 PASS。再修正 CPU 乘法器與 EW 的兩條路徑後改為 100 MHz：post-route WNS Vivado 2024.1 +0.041 ns、2024.2 +0.077 ns（TNS 都是 0，WHS +0.006 ns）；兩個版本的 bitstream 上板都 5/5 PASS，60,995,045 cycles，609 ms；15 筆非公開輸入也全部 PASS。

### 優化：FFN Down 最後一塊的寫回也放到背景

**問題**
FFN Down 依 K 切塊後（K-split），中間塊已經在背景計算，但每組 N 的最後一個 K 塊要等 requant 並寫回記憶體之後，RUN 才完成。這段時間陣列只能空等，不能接著算下一組 N。

**修改內容**
1. **RTL**（`NPU_JobDecode.v`，一個條件）：drain behind（RUN 的 rs2[4]）原本只接受同時是第一個也是最後一個 K 塊的 RUN（rs2[2:1] = 3），現在只要是最後一塊（rs2[2] = 1）就可以。它接著用前幾塊以 rs2[11] 累加的那半個 C。
2. **driver**（`npu_final.cc` 的 `GemmKSplit`）：最後一塊改用 `NPU_RUN_BEHIND`，寫回時下一組已經開始計算。CT slot 每兩步交替，drain 指定 R bank 1，讓後面的 LOAD_B / LOAD_A 不必等寫回。整層的最後一個 RUN 仍等自己寫完才完成。
3. **時序**（`ID_Reg.v`、`Decode.v`、`Backend_top.v`）：EX 的分支比較結果原本在同一拍控制 ID 階段全部暫存器的 enable。`pc`、`pc4` 只在指令有效時才會用到，flush 時 `valid` 和 `inst` 已清成 0，所以這兩個不必跟著清，enable 改用不含 flush 的 `pc_en`。這樣分支比較少接 64 個暫存器。

新 driver 必須搭配新的 bitstream，配舊的會從錯的半個 C 寫回，結果錯誤。舊 driver 配新的 bitstream 沒有問題。

**正確性**
`tb_npu_fc` 新增 K 切塊的模式，輸出和 TFLM reference 逐 byte 相同（舊 RTL 在這個模式會失敗）；`tb_gemm_core`、`tb_npu`、`tb_npu_ew` 全部通過。host 模型上 5 筆公開測資全部 PASS。CPU 的修改用 `soc_sim` 的三支程式確認，總 cycle 數和 D-cache 寫回次數都和修改前相同。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。

**效果**
5 筆公開測資從 60,995,045 降到 60,439,039 cycles（609.9 ms → 604.4 ms），減少約 0.9%。post-route WNS（Vivado 2024.1）從 +0.041 ns 變成 +0.191 ns，TNS 0；只改 drain、不改 CPU 時是 −0.150 ns，不能使用。

**修改的檔案**
`Platform/hw/srcs/NPU_JobDecode.v`、`Platform/hw/srcs/NPU.v`（只有註解）、`Platform/hw/srcs/README.md`、`Platform/hw/srcs/sources_1/imports/ID_Reg.v`、`Decode.v`、`Backend_top.v`、`Platform/sw/project/npu_final.cc`、`Platform/hw/sim/host_npu/npu_model.cc`、`Platform/hw/sim/tb_npu_fc.v`

### 優化：FC 與 BATCH_MATMUL 的 job 只算一次

**問題**
每次 Eval 都要從 TFLM 的 tensor 重新取得位址、形狀和量化參數，組成給 NPU 的 `GemmJob`；FC 還會替下一個 FC 再組一次（預先載入權重用）。這段時間 NPU 大多沒有工作。板上量測，一個 FC 送出第一個 NPU 指令前要花 8k～19k cycles。把同一段連跑兩次，V 的 FC 從 10.7k 降到 4.2k，只清 I-cache 又回到 11.5k，所以有一大部分是從 DDR 重新載入程式碼。

**修改內容**
1. **FC**（`fc_npu.cc`）：job 和摺進輸出的 RESHAPE / TRANSPOSE layout 在第一次 Eval 時算好，存在 node 的 `OpData`（`KeptJob`），之後直接用。下一個 FC 的預先載入也用同一份。
2. **BATCH_MATMUL**（`batch_matmul.cc`）：`BatchMatMulNpuJob` 同樣只算一次。`NpuBatchMatMul` 原本自己重寫一份相同的檢查與設定，改成直接呼叫它。
3. **何時重算**：Prepare 會清掉記錄，重新 `AllocateTensors` 之後會再算一次。不能在 Prepare 就先算，那時 tensor 還沒有記憶體位址。每次推論會變的部分（context 的 scratch buffer、K 切塊的狀態）仍然每次判斷。

只改軟體，bitstream 不變。

**正確性**
host 模型上，5 筆公開測資送給 NPU 的命令序列（遮掉主機位址後）和修改前完全相同；另外 270 筆隨機輸入，加上公開測資與遮罩等邊界情況，輸出和 TFLM 原本的 kernel 逐位元相同。上板測試 5 筆公開測資，output[0] 和 output[1] 全部 PASS。

**效果**
同一個 bitstream 上，5 筆公開測資從 60,438,095 降到 59,167,822 cycles（604.4 ms → 591.7 ms），減少約 2.1%。

**修改的檔案**
`Platform/sw/project/fc_npu.cc`、`Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc`
