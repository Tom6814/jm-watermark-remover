# jm-watermark-remover

专门用于检测并去除漫画图片左下角固定 `jmcomic` 半透明水印的 Python 命令行工具。

该工具针对的是已经写入图片像素的栅格水印，不是网页 DOM、CSS 覆盖层或元数据。处理时会先自动判断水印是否存在，再执行反透明叠加、JPEG 压缩痕迹抑制、纹理保护降噪和平坦区域修复。

## 主要特性

- 自动识别左下角固定水印，未检测到水印的图片默认原样复制
- 支持单张图片和目录批处理
- 支持 JPEG、PNG、WebP、BMP、TIFF 输入
- 默认输出无损 PNG，也可以保持原始格式
- 尽量保留漫画网点、线条和复杂纹理
- 对白底、黑底、平滑渐变等区域做保守修复，减少压缩残影
- 可输出 CSV 批处理报告

## 安装

Python 版本要求：`3.10+`

```bash
pip install git+https://github.com/Tom6814/jm-watermark-remover.git
```

本地源码安装：

```bash
git clone https://github.com/Tom6814/jm-watermark-remover.git
cd jm-watermark-remover
pip install .
```

## 使用方法

处理单张图片：

```bash
jm-clean input.jpg output.png
```

批量处理目录：

```bash
jm-clean input_dir output_dir --report report.csv
```

保持原始图片格式：

```bash
jm-clean input_dir output_dir --format original
```

强制处理检测不到水印的图片：

```bash
jm-clean input.jpg output.png --force
```

增强清理强度：

```bash
jm-clean input.jpg output.png --strength 12
```

也可以使用完整命令名：

```bash
jm-watermark-remover input_dir output_dir
```

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--threshold` | 水印检测阈值，默认 `0.30` |
| `--force` | 即使未检测到水印也强制处理 |
| `--denoise` | 残影清理模式：`bm3d`、`nlm`、`adaptive`、`median`、`none` |
| `--strength` | 清理强度，默认 `9.0`，可尝试 `12` 或更高 |
| `--skip-unmarked` | 不复制无水印图片 |
| `--format` | 输出格式：`png`、`jpeg`、`webp`、`original` |
| `--quality` | JPEG/WebP 输出质量，默认 `95` |
| `--report` | 输出 CSV 检测和处理报告 |
| `--no-jpeg-project` | 关闭 JPEG 系数格点约束修正 |

## 算法说明

处理流程大致如下：

1. 在固定的左下角 `230×70` 区域检测水印相关性。
2. 使用提取出的透明度模板执行反透明叠加：
   `original = (observed - alpha × watermark_color) / (1 - alpha)`。
3. 对 JPEG 输入执行亮度通道系数格点约束，降低重新反推后不符合压缩结构的噪声。
4. 使用 BM3D 亮度降噪和局部软阈值抑制压缩振铃，同时尽量保留网点纹理。
5. 检测真正平坦/低纹理区域，只在这些区域执行保守 inpainting，避免涂抹漫画线条和网点。

## 已知限制

水印不是后期网页图层，而是已经经过有损 WebP/JPEG 压缩并写入原始像素。因此从信息论上说，无法保证逐 bit 完全还原成“从未加水印”的原始文件。

当前目标是做到视觉上尽量无痕。白底、黑底、平坦渐变和大多数漫画页面效果较好；极端密集网点区域在大幅放大后仍可能存在非常淡的压缩痕迹，后续版本会继续改进。

## 开发与测试

```bash
git clone https://github.com/Tom6814/jm-watermark-remover.git
cd jm-watermark-remover
python3 -m pip install -e .
python3 -m pytest -q tests
```

项目入口：

- CLI：`jm_watermark_remover/cli.py`
- 核心算法：`jm_watermark_remover/core.py`
- 水印模板：`jm_watermark_remover/data/watermark.npz`
