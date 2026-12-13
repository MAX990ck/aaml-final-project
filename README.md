# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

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
