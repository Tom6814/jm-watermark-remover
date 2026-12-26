# jmwr — Rust 推理前端

`jmcomic` 透明水印去除管线的纯 Rust 实现，与 Python 版逐比特对齐验证。

## 构建与使用

```bash
cargo build --release
./target/release/jmwr input.png output.png        # 单张
./target/release/jmwr input_dir/ output_dir/      # 批量（自动多核并行）
```

支持 PNG/JPEG/WebP 输入输出。无水印图片原样字节拷贝，不做任何重编码。

## 与 Python 版对比

| 指标 | Python 版 | Rust 版 |
|---|---|---|
| 峰值内存（1024×1536 样张） | 227–279 MB | **65 MB** |
| 单张耗时（8 核服务器） | 0.75 s | 0.7–1.2 s |
| 批量吞吐 | 多进程并行 | 线程并行，27 张 5 秒 |
| 依赖 | torch-free 但仍需 scipy/cv2/onnxruntime | 单一静态二进制，零运行时依赖 |

## 正确性验证（对齐 Python 参考实现）

- **数值原语**：scipy/cv2 高斯滤波（含导数核、定点 uint8 卷积）、Sobel、中值滤波、Canny（严格按 OpenCV 源码移植 TG22 扇区量化+滞后阈值）、INTER_AREA/CUBIC 缩放、形态学操作——全部与 scipy/cv2 逐比特一致（`cargo test` + `/tmp/primtest` 对拍 0 失配）
- **检测**：左/右水印检测分数与 Python 参考 27/27 样本一致
- **JPEG/WebP 解码**：与 PIL 解码逐比特一致
- **ONNX 推理**：tract 纯 Rust 推理与 onnxruntime 最大偏差 2.4e-7
- **端到端**：27 张真实样本中无水印图全部逐比特一致；带水印图绝大多数像素一致或差 1，最差样本在暗部平坦区有局域差异——根因是浮点非结合性经二值掩码阈值放大，**双方向输出均为有效校正**，目视质量平级，水印残留检测均为零

已知非确定性：批量并行时推理引擎内部浮点归约顺序随线程调度变化，极少数像素可能 ±1（onnxruntime 同有此性质）；单张运行完全确定。

## 关键移植细节

- `np.rint` 是 half-even 舍入，对应 Rust `round_ties_even()`（不是 `.round()`）
- scipy `binary_erosion` 边界外视为 false（`border_value=0`）
- scipy reflect 模式重复边缘采样（周期 2n），cv2 reflect101 不重复（周期 2n-2）
- 裁剪必须保持 JPEG 块网格相位对齐：`crop_h += (h - crop_h) % 16`
- scipy 稀疏求解为 float64 精确 LU；Rust 端用 float64 BiCGSTAB 迭代（tol 1e-9）
