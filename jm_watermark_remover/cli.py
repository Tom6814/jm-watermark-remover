from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .core import DEFAULT_THRESHOLD, SUPPORTED_EXTENSIONS, process_image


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
        description="Remove the fixed bottom-left jmcomic watermark from comic images.",
    )
    p.add_argument("input", type=Path, help="input image or directory")
    p.add_argument("output", type=Path, help="output file or directory")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="watermark detection threshold (default: %(default)s)")
    p.add_argument("--force", action="store_true", help="process even when watermark detection is negative")
    p.add_argument("--denoise", choices=["auto", "hybrid", "lama", "bm3d", "nlm", "adaptive", "median", "none"], default="auto", help="residue cleanup mode (default: %(default)s)")
    p.add_argument("--strength", type=float, default=9.0, help="denoise strength, 1-30 (default: %(default)s)")
    p.add_argument("--lama-model", type=Path, help="path to big-lama TorchScript model; downloaded automatically when omitted")
    p.add_argument("--energy-cut", type=float, default=7.0, help="spectral energy threshold for preserving artwork detail in hybrid mode (default: %(default)s)")
    p.add_argument("--correction", choices=["auto", "drunet", "small", "none"], default="auto", help="compression-residue correction model (default: %(default)s)")
    p.add_argument("--skip-unmarked", action="store_true", help="do not copy images where no watermark is detected")
    p.add_argument("--format", choices=["png", "jpeg", "jpg", "webp", "original"], default="png", help="output format; png is lossless (default: %(default)s)")
    p.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality when applicable (default: %(default)s)")
    p.add_argument("--jpeg-project", action="store_true", help="enable experimental JPEG coefficient lattice correction")
    p.add_argument("--report", type=Path, help="write CSV detection/processing report")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inp = args.input
    out = args.output
    if not inp.exists():
        print(f"error: input does not exist: {inp}", file=sys.stderr)
        return 2

    jobs = list(image_files(inp))
    if not jobs:
        print("error: no supported images found", file=sys.stderr)
        return 2

    input_is_file = inp.is_file()
    rows = []
    errors = 0
    changed = 0
    copied = 0
    skipped = 0

    for src, rel in jobs:
        if input_is_file:
            if out.suffix:
                dst = out
            else:
                dst = out / output_name(src.name, args.format)
        else:
            dst = out / output_name(rel, args.format)

        result = process_image(
            src,
            dst,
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
        )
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
            print(f"{status:16s} {detail:18s} {src}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["input", "output", "score", "beta", "status", "error"])
            writer.writeheader()
            writer.writerows(rows)

    print(f"done: {changed} cleaned, {copied} copied unmarked, {skipped} skipped, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
