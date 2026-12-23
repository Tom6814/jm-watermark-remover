# jm-watermark-remover

专门用于检测并去除漫画图片左下角固定 `jmcomic` 半透明水印的 Python 命令行工具。

![去水印效果展示](docs/images/hero.png)

该工具针对的是已经写入图片像素的栅格水印，不是网页 DOM、CSS 覆盖层或元数据。当前版本默认使用随仓库分发的专用小型端到端模型（约 120 万参数、模型文件约 5 MB、单张峰值内存约 220 MB、CPU 单张约 1–2 秒）完成全部去水印步骤：它以自适应反透明叠加结果为物理基础，同时接收水印 alpha/边缘位置特征、JPEG 块相位、压缩噪声特征、频谱/线条/轮廓结构特征以及边缘感知扩散重建的平滑表面先验，直接预测水印影响区的修正量。该小模型使用“最佳混合管线蒸馏 + 精确压缩目标约束”在 1200 余部韩漫/日漫/全彩/黑白漫画与 1200 余组定向合成场景（平坦色块、调色板、自然平滑渐变、UI 硬边界）× 11 种压缩链上训练，覆盖面包括原始 WebP、网站转码 JPEG、浏览器 PNG 与二次压缩输入。对未压缩或极轻压缩输入，残影必要性门控会自动降低干预强度，避免过度处理。对少数被重复叠加两次的水印，程序会根据反推后的残余相关性自动执行第二轮反演。

如果追求极限质量且不计成本，仍可显式启用 `--denoise hybrid` 使用完整的“DRUNet/SCUNet 压缩残影校正 + 频谱细节保护 + 内容感知 LaMa 修复”多模型管线（需要 `[lama]` 额外依赖，模型合计约 390 MB，单张峰值内存约 1.2 GB）；在目前的验证中，默认小模型的输出与该混合管线在视觉上基本一致。

## 效果展示

以下每组图片左侧为处理前（含水印）、右侧为处理后，均为左下角水印区域的原尺寸裁切，未做任何修饰：

**红色/橙色平涂背景**——此类饱和色平坦区域是压缩残影最明显、传统方法最难处理的场景：

![红色背景](docs/images/showcase_red.png)

**密集网点**——网点是漫画最关键的细节，处理后完整保留、无任何涂抹：

![密集网点](docs/images/showcase_halftone.png)

**肤色与平滑渐变**：

![肤色渐变](docs/images/showcase_skin.png)

**纯白背景**：

![纯白背景](docs/images/showcase_white.png)

**黑白线稿**：

![线稿](docs/images/showcase_lineart.png)

**金黄/暖色渐变**：

![暗色场景](docs/images/showcase_dark.png)

以上效果来自 337 张随机真实带水印样张的全量验证：处理后水印检测分数全部降至阈值以下，逐张放大复核视觉干净；30 张无水印图片检测零误报，未检测到水印的图片默认原样复制、不会被误改。

## 主要特性

- 默认单个小模型完成全部处理：无需下载大模型，无需 GPU，单张约 1–2 秒、峰值内存约 220 MB
- 自动识别左下角固定水印；未检测到水印的图片默认原样复制
- 自动识别并处理少量重复叠加的水印
- 支持原始 WebP、网站转码 JPEG、浏览器另存 PNG、二次压缩 JPEG、BMP、TIFF 输入
- 支持单张图片和目录批处理
- 默认输出无损 PNG，也可以保持原始格式
- 优先保留漫画网点、线条、文字和复杂纹理
- 训练时蒸馏了 DRUNet/SCUNet/LaMa 多模型混合管线的修复能力，小模型单独即可达到同等视觉效果
- 可选 `--denoise hybrid` 启用完整多模型管线用于对照实验
- 可输出 CSV 批处理报告

## 安装

Python 版本要求：`3.10+`。

标准安装（默认小型专用模型，无需 PyTorch）：

```bash
pip install git+https://github.com/Tom6814/jm-watermark-remover.git
```

本地源码安装：

```bash
git clone https://github.com/Tom6814/jm-watermark-remover.git
cd jm-watermark-remover
pip install -e .
```

如需使用多模型混合管线（`--denoise hybrid`），额外安装 PyTorch 依赖：

```bash
pip install "jm-watermark-remover[lama] @ git+https://github.com/Tom6814/jm-watermark-remover.git"
```

## 修复模型

默认的 `student` 模式使用随仓库分发的专用小型 ONNX 模型（约 5 MB，位于包内 `data/student.onnx`），不需要任何下载。

仅当显式使用 `auto` 或 `hybrid` 模式时，程序才会自动下载三个深度学习模型并执行 SHA-256 校验：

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

显式使用多模型混合管线（需要 `[lama]` 依赖并下载约 390 MB 模型）：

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
| `--denoise` | 修复模式：`student`（默认小型专用模型）、`hybrid`/`lama`（多模型混合）、`bm3d`、`nlm`、`adaptive`、`median`、`none` |
| `--lama-model` | 指定 big-lama TorchScript 模型路径 |
| `--student-model` | 指定自定义学生模型路径（`.onnx` 或 `.pt`） |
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

默认 `student` 模式处理流程大致如下：

1. 在固定的左下角 `230×70` 区域检测水印相关性；未检测到水印的图片默认原样复制。
2. 使用提取出的逐像素透明度和颜色模板执行反透明叠加：
   `original = (observed - alpha × watermark_color) / (1 - alpha)`。
   若第一次反推后仍检测到强水印相关性，则按重复叠加模型自动执行第二、最多第三轮反演。
3. 为左下角切块计算一组轻量手工特征：水印 alpha/边缘/位置通道、JPEG 块相位正余弦、局部压缩噪声统计与水印残影比例、频谱峰值/能量、线条与连续色调轮廓响应，并用边缘感知扩散对可证明平滑的区域做连通分量级表面重建，作为模型的平滑先验；压缩噪声水平低的输入会通过残影必要性门控自动减弱甚至跳过修复，避免误伤高质量原图。
4. 小型卷积学生模型（pix2 像素重排骨干，约 120 万参数，ONNX 推理）在上述特征与反推图上预测水印影响区的衰减量、低频色偏与有限细节残差，只在左下角水印影响范围内做软边界合成。
5. 学生模型训练时使用“最佳混合管线教师蒸馏 + 结构化区域精确压缩目标”的复合目标：平滑/随机纹理区域向多模型混合管线的最优输出学习，网点、线条和大轮廓区域直接回归无损真值，从而同时获得混合管线的修复能力与对原始细节的忠实保留。训练数据覆盖 1200 余部真实韩漫/日漫/全彩/黑白漫画与定向合成的平坦、调色板、自然平滑、UI 硬边界场景，每条样本包含原始、多个上游 WebP 质量、网站转码 JPEG、二次压缩等 11 种压缩链。

可选的 `hybrid` 模式（需 `[lama]` 依赖）使用完整的多模型管线：DRUNet 去块效应、SCUNet 真实图像去噪、LaMa 生成式修复与频谱/结构保护门控。它计算成本高一个数量级，在当前验证中与默认小模型视觉差异很小，主要用于对照实验。

## 已知限制

水印已经经过有损 WebP/JPEG 压缩并写入原始像素，因此从信息论上说，无法保证逐 bit 完全还原成“从未加水印”的原始文件。当前目标是做到正常阅读和放大检查时视觉上尽量无痕。

漫画中偶尔出现的另一类彩色/橙色旧版水印（位置多在底部中间或偏右）与左下角透明水印不是同一类，当前版本不会处理，后续会以独立模型支持。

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
