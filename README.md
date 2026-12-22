# jm-watermark-remover

专门用于检测并去除漫画图片左下角固定 `jmcomic` 半透明水印的 Python 命令行工具。

该工具针对的是已经写入图片像素的栅格水印，不是网页 DOM、CSS 覆盖层或元数据。当前版本使用“自适应反透明叠加 + DRUNet/SCUNet 压缩残影校正 + 频谱细节保护 + 内容感知 LaMa 深度学习修复”的混合管线：文字、线条、网点和复杂纹理优先保留原始像素信息；除确认的强周期网点外的大部分区域会由预训练 DRUNet 去块效应网络压低压缩颗粒；内置轻量网络作为下载失败时的备用方案；大尺度连续色调轮廓会在校正后的反推图上识别并保护，避免生成式模型替换真实形状；SCUNet 真实图像去噪模型只在其甚低频结构与 DRUNet 一致的位置选择性融合；随后再把 LaMa 的生成式修复结果与 SCUNet 做局部低频一致性校验：一致时优先采用更干净的 LaMa 填充，不一致时退回独立网络校正，避免生成模型把邻近文字或彩色内容 hallucinate 到平坦区域；平坦区域使用宽遮罩修复压缩光晕；皮肤、胶片颗粒等无固定结构的随机纹理使用完整区域重建，避免水印形状的上下文泄漏。对少数被重复叠加两次的水印，程序会根据反推后的残余相关性自动执行第二轮反演。

## 主要特性

- 自动识别左下角固定水印；未检测到水印的图片默认原样复制
- 自动识别并处理少量重复叠加的水印
- 支持原始 WebP、网站转码 JPEG、浏览器另存 PNG、二次压缩 JPEG、BMP、TIFF 输入
- 支持单张图片和目录批处理
- 默认输出无损 PNG，也可以保持原始格式
- 优先保留漫画网点、线条、文字和复杂纹理
- 使用成熟 DRUNet 去块效应模型校正连续色调、线稿和平坦区域里的压缩残影
- 在低细节连续色调区域选择性融合 SCUNet，并用 SCUNet/LaMa 一致性门控选择更可靠的最终像素
- 使用 LaMa 修复平坦区域、渐变、皮肤/3D 噪声等容易被传统算法留下残影的区域
- 首次运行时自动下载并校验修复模型
- 可输出 CSV 批处理报告

## 安装

Python 版本要求：`3.10+`。

推荐安装完整高质量版本（包含 PyTorch）：

```bash
pip install "jm-watermark-remover[lama] @ git+https://github.com/Tom6814/jm-watermark-remover.git"
```

本地源码安装：

```bash
git clone https://github.com/Tom6814/jm-watermark-remover.git
cd jm-watermark-remover
pip install -e '.[lama]'
```

也可以只安装基础版本：

```bash
pip install git+https://github.com/Tom6814/jm-watermark-remover.git
```

基础版本会自动退回传统 BM3D 修复管线，质量低于完整版本；因此正式使用建议安装 `[lama]`。

## 修复模型

首次使用 `auto` 或 `hybrid` 模式时，程序会自动下载三个深度学习模型并执行 SHA-256 校验：

```text
~/.cache/jm-watermark-remover/big-lama.pt                    # 约 197 MB
~/.cache/jm-watermark-remover/drunet_deblocking_color.pth    # 约 125 MB
~/.cache/jm-watermark-remover/scunet_color_real_psnr.pth       # 约 69 MB
```

可以用 `--lama-model /path/to/big-lama.pt` 指定已有 LaMa 模型，或用环境变量 `JM_LAMA_MODEL` 指定默认路径。两个模型的下载目录都可以通过 `JM_WATERMARK_REMOVER_CACHE` 修改。

LaMa 模型来源：[Sanster/models](https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt)，原项目使用 Apache License 2.0。DRUNet 去块效应模型来自 Kai Zhang 的 MIT 许可 [KAIR/DPIR](https://github.com/cszn/DPIR) 项目；SCUNet 真实图像去噪模型来自 Apache License 2.0 的 [SCUNet](https://github.com/cszn/SCUNet) 项目，其网络结构文件已按许可证要求保留出处说明。若 DRUNet 下载失败，程序会自动退回随仓库分发的轻量校正网络；若 SCUNet 或 `einops` 不可用，会自动跳过这一路选择性增强。

## 使用方法

处理单张图片：

```bash
jm-clean input.webp output.png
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

显式使用高质量 LaMa 混合模式：

```bash
jm-clean input.jpg output.png --denoise hybrid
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
| `--denoise` | 修复模式：`auto`、`hybrid`、`bm3d`、`nlm`、`adaptive`、`median`、`none`；默认 `auto` |
| `--lama-model` | 指定 big-lama TorchScript 模型路径 |
| `--energy-cut` | 频谱能量保护阈值，默认 `7.0`；越低越保守，越高越倾向 LaMa 修复 |
| `--correction` | 压缩残影校正：`auto`、`drunet`、`small`、`none`；默认 `auto` |
| 环境变量 `JM_TORCH_THREADS` | 限制 PyTorch CPU 线程数，便于批量并行处理；默认最多 8 |
| `--strength` | 传统 BM3D/NLM 模式的清理强度，默认 `9.0` |
| `--skip-unmarked` | 不复制无水印图片 |
| `--format` | 输出格式：`png`、`jpeg`、`webp`、`original` |
| `--quality` | JPEG/WebP 输出质量，默认 `95` |
| `--report` | 输出 CSV 检测和处理报告 |
| `--jpeg-project` | 启用实验性的 JPEG 系数格点约束；当前默认关闭 |

## 输入质量建议

优先处理从原始图床直接取得并只做过无损解码的 WebP 图片。可以使用 [JMComic-Crawler-Python](https://github.com/hect0x7/JMComic-Crawler-Python) 下载并还原切片，保存为 PNG 或保持原始 WebP，再交给本工具处理。

本工具同时兼容以下输入链路：

1. 原始 WebP 无损解码后的像素；
2. 网站转码后的 JPEG；
3. 浏览器另存或截图得到的 PNG；
4. 其他软件二次压缩后的 JPEG/WebP。

如果只追求最高质量，请尽量避免在输入本工具之前再次保存为有损 JPEG/WebP。输出建议使用默认 PNG。

## 算法说明

处理流程大致如下：

1. 在固定的左下角 `230×70` 区域检测水印相关性。
2. 使用提取出的逐像素透明度和颜色模板执行反透明叠加：
   `original = (observed - alpha × watermark_color) / (1 - alpha)`。
3. 若第一次反推后仍检测到强水印相关性，则按重复叠加模型自动执行第二、最多第三轮反演。
4. 对反推区域计算局部频谱峰值和结构频带能量，用多尺度 Hessian 响应识别低对比度细线，并用小滞后自相关振荡识别压缩后仍然规则排列的低对比度网点；同时在校正后的反推图上用大尺度模糊边缘检测识别连续色调物体轮廓。
5. 同时具备高相干性与高频能量的文字、网点和复杂纹理，以及细长线条/大尺度轮廓，主要保留反透明或网络校正结果，避免生成式模型篡改原图细节。
6. 水印不透明度越高的位置，细节保护阈值越高，因为那里的压缩残影也最强。
7. 非随机平滑区域使用加宽遮罩，让 LaMa 覆盖水印边缘的压缩光晕；送入模型时在图片底边反射补足上下文，减少边缘伪影。
8. 除确认是高能量周期网点的区域外，均使用 DRUNet 压低反推放大后的压缩颗粒；噪声强度图会随水印 alpha 逐像素增大，强周期网点采用精确反推与 DRUNet 校正的折中融合，并结合小滞后自相关振荡检测识别低对比度点阵，既压低噪声又避免网点微纹理被网络改写。
9. 对 SCUNet 输出计算与 DRUNet 的甚低频差异，只在结构一致的位置融合；最终再比较 LaMa 与 SCUNet 的局部低频一致性。二者一致说明修复结果描述同一底层表面，可优先采用更干净的 LaMa；差异过大则说明 LaMa 可能 hallucinate 邻近文字、线条或彩色内容，此时退回独立网络校正。这样既利用两种模型的优势，又避免生成式修复篡改细节。
10. 皮肤噪声、胶片颗粒等缺少周期结构的随机纹理使用完整水印矩形遮罩重建，避免修复模型把水印轮廓当作上下文复制。
11. 只在水印影响范围内做软边界合成，避免在处理区域边缘产生接缝。

## 已知限制

水印已经经过有损 WebP/JPEG 压缩并写入原始像素，因此从信息论上说，无法保证逐 bit 完全还原成“从未加水印”的原始文件。当前目标是做到正常阅读和放大检查时视觉上尽量无痕。

生成式 inpainting 在极少数包含细小文字、复杂标志或独特图案的区域仍可能与原始像素存在差异；遇到这类图片可以尝试降低 `--energy-cut`，例如：

```bash
jm-clean input.jpg output.png --energy-cut 5
```

## 开发与测试

```bash
git clone https://github.com/Tom6814/jm-watermark-remover.git
cd jm-watermark-remover
python3 -m pip install -e '.[lama]'
python3 -m pytest -q tests
```

项目入口：

- CLI：`jm_watermark_remover/cli.py`
- 核心算法：`jm_watermark_remover/core.py`
- 水印模板：`jm_watermark_remover/data/watermark.npz`
