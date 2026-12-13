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
