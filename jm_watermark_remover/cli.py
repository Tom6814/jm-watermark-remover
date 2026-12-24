from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import sys
from pathlib import Path

from .core import DEFAULT_THRESHOLD, SUPPORTED_EXTENSIONS, process_image


def _worker_init() -> None:
    # Parallel workers each use a single thread everywhere: N workers on N cores
    # beat N workers times M library threads fighting over the same cores.
    for var in ("JM_ONNX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _worker(job):
    src, rel, dst, kwargs = job
    result = process_image(src, dst, **kwargs)
    return src, rel, dst, result


def image_files(root: Path):
    if root.is_file():
        yield root, root.name
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path, path.relative_to(root).as_posix()


def output_name(rel: str, image_format: str) -> str:
    if image_format == "original":
        return rel
    p = Path(rel)
    suffix = ".jpg" if image_format in {"jpg", "jpeg"} else f".{image_format}"
    return str(p.with_suffix(suffix))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="jm-watermark-remover",
        description="去除漫画图片左下角固定的 jmcomic 半透明水印。",
    )
    p.add_argument("input", type=Path, help="输入图片或目录")
    p.add_argument("output", type=Path, help="输出文件或目录")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="水印检测阈值（默认：%(default)s）")
    p.add_argument("--force", action="store_true", help="即使未检测到水印也强制处理")
    p.add_argument("--denoise", choices=["auto", "hybrid", "lama", "student", "bm3d", "nlm", "adaptive", "median", "none"], default="student", help="残影清理模式（默认：%(default)s）")
    p.add_argument("--strength", type=float, default=9.0, help="传统降噪强度，1-30（默认：%(default)s）")
    p.add_argument("--lama-model", type=Path, help="big-lama TorchScript 模型路径；缺省时自动下载")
    p.add_argument("--energy-cut", type=float, default=7.0, help="混合模式中保留画面细节的频谱能量阈值（默认：%(default)s）")
    p.add_argument("--correction", choices=["auto", "drunet", "small", "none"], default="auto", help="压缩残影校正模型（默认：%(default)s）")
    p.add_argument("--student-model", type=Path, help="专用小型学生模型路径；仅 --denoise student 使用")
    p.add_argument("--student-passes", type=int, default=1, help="学生模型迭代次数（默认：%(default)s）")
    p.add_argument("--skip-unmarked", action="store_true", help="不复制未检测到水印的图片")
    p.add_argument("--format", choices=["png", "jpeg", "jpg", "webp", "original"], default="png", help="输出格式；PNG 无损（默认：%(default)s）")
    p.add_argument("--quality", type=int, default=95, help="JPEG/WebP 输出质量（默认：%(default)s）")
    p.add_argument("--jpeg-project", action="store_true", help="启用实验性的 JPEG 系数格点约束")
    p.add_argument("--report", type=Path, help="写出 CSV 检测与处理报告")
    p.add_argument("--jobs", "-j", type=int, default=0, help="并行处理的进程数；0 表示自动（按 CPU 核数，仅目录批处理时生效，默认：%(default)s）")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inp = args.input
    out = args.output
    if not inp.exists():
        print(f"错误：输入不存在：{inp}", file=sys.stderr)
        return 2

    jobs = list(image_files(inp))
    if not jobs:
        print("错误：没有找到支持的图片", file=sys.stderr)
        return 2

    input_is_file = inp.is_file()
    rows = []
    errors = 0
    changed = 0
    copied = 0
    skipped = 0

    def dst_for(src, rel):
        if input_is_file:
            if out.suffix:
                return out
            return out / output_name(src.name, args.format)
        return out / output_name(rel, args.format)

    kwargs = dict(
        threshold=args.threshold,
        force=args.force,
        denoise=args.denoise,
        strength=args.strength,
        copy_unmarked=not args.skip_unmarked,
        image_format=args.format,
        quality=args.quality,
        jpeg_project=args.jpeg_project,
        lama_model=args.lama_model,
        energy_cut=args.energy_cut,
        correction=args.correction,
        student_model=args.student_model,
        student_passes=args.student_passes,
    )
    job_args = [(src, rel, dst_for(src, rel), kwargs) for src, rel in jobs]

    workers = args.jobs
    if workers <= 0:
        workers = min(len(jobs), os.cpu_count() or 1) if len(jobs) > 1 else 1
    workers = max(1, min(workers, len(jobs)))

    if workers > 1:
        pool = multiprocessing.Pool(workers, initializer=_worker_init)
        results_iter = pool.imap(_worker, job_args, chunksize=1)
    else:
        pool = None
        results_iter = (_worker(j) for j in job_args)

    for src, rel, dst, result in results_iter:
        if result.error:
            errors += 1
            status = "error"
        elif result.changed:
            changed += 1
            status = "cleaned"
        elif result.copied:
            copied += 1
            status = "copied-unmarked"
        else:
            skipped += 1
            status = "skipped-unmarked"

        rows.append({
            "input": str(src),
            "output": str(result.output_path or ""),
            "score": f"{result.detection.score:.4f}",
            "beta": f"{result.detection.beta:.4f}",
            "status": status,
            "error": result.error or "",
        })
        if not args.quiet:
            detail = f"score={result.detection.score:.3f}"
            if result.error:
                detail += f" error={result.error}"
            status_name = {"cleaned": "已去水印", "copied-unmarked": "无水印复制", "skipped-unmarked": "无水印跳过", "error": "错误"}.get(status, status)
            print(f"{status_name:10s} {detail:18s} {src}")

    if pool is not None:
        pool.close()
        pool.join()

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["input", "output", "score", "beta", "status", "error"])
            writer.writeheader()
            writer.writerows(rows)

    print(f"完成：{changed} 张已去水印，{copied} 张无水印已复制，{skipped} 张跳过，{errors} 个错误")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
