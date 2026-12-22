from __future__ import annotations

import hashlib
import os
from pathlib import Path
import urllib.request

DRUNET_MODEL_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/drunet_deblocking_color.pth"
DRUNET_MODEL_SHA256 = "b26323e888230b1b5b58957add8dc9b9ea7fa2f69bdf6a0c3cca9db82167209f"


def cache_dir() -> Path:
    root = os.environ.get("JM_WATERMARK_REMOVER_CACHE")
    path = Path(root).expanduser() if root else Path.home() / ".cache" / "jm-watermark-remover"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_model_path() -> Path:
    return cache_dir() / "drunet_deblocking_color.pth"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path: str | Path | None = None) -> Path:
    custom_path = path is not None
    path = Path(path).expanduser() if path is not None else default_model_path()
    if path.exists():
        if sha256_file(path) == DRUNET_MODEL_SHA256:
            return path
        if custom_path:
            raise RuntimeError(f"DRUNet model hash mismatch: {path}")
        path.unlink()
    tmp = path.with_suffix(path.suffix + ".download")
    try:
        urllib.request.urlretrieve(DRUNET_MODEL_URL, tmp)
        if sha256_file(tmp) != DRUNET_MODEL_SHA256:
            raise RuntimeError("downloaded DRUNet model failed SHA-256 verification")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


# Architecture reproduced from Kai Zhang's MIT-licensed DPIR/KAIR UNetRes.
# Only the layer types needed by drunet_deblocking_color.pth are implemented.
def build_drunet():
    from torch import nn

    class ResBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.res = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            )

        def forward(self, x):
            return x + self.res(x)

    def res_sequence(channels: int, count: int = 4):
        return [ResBlock(channels) for _ in range(count)]

    class UNetRes(nn.Module):
        def __init__(self):
            super().__init__()
            nc = [64, 128, 256, 512]
            self.m_head = nn.Conv2d(4, nc[0], 3, padding=1, bias=False)
            self.m_down1 = nn.Sequential(
                *res_sequence(nc[0]),
                nn.Conv2d(nc[0], nc[1], 2, stride=2, bias=False),
            )
            self.m_down2 = nn.Sequential(
                *res_sequence(nc[1]),
                nn.Conv2d(nc[1], nc[2], 2, stride=2, bias=False),
            )
            self.m_down3 = nn.Sequential(
                *res_sequence(nc[2]),
                nn.Conv2d(nc[2], nc[3], 2, stride=2, bias=False),
            )
            self.m_body = nn.Sequential(*res_sequence(nc[3]))
            self.m_up3 = nn.Sequential(
                nn.ConvTranspose2d(nc[3], nc[2], 2, stride=2, bias=False),
                *res_sequence(nc[2]),
            )
            self.m_up2 = nn.Sequential(
                nn.ConvTranspose2d(nc[2], nc[1], 2, stride=2, bias=False),
                *res_sequence(nc[1]),
            )
            self.m_up1 = nn.Sequential(
                nn.ConvTranspose2d(nc[1], nc[0], 2, stride=2, bias=False),
                *res_sequence(nc[0]),
            )
            self.m_tail = nn.Conv2d(nc[0], 3, 3, padding=1, bias=False)

        def forward(self, x0):
            x1 = self.m_head(x0)
            x2 = self.m_down1(x1)
            x3 = self.m_down2(x2)
            x4 = self.m_down3(x3)
            x = self.m_body(x4)
            x = self.m_up3(x + x4)
            x = self.m_up2(x + x3)
            x = self.m_up1(x + x2)
            return self.m_tail(x + x1)

    return UNetRes()


_MODEL = None
_MODEL_PATH: Path | None = None
_DEVICE = None


def load_model(model_path: str | Path | None = None):
    global _MODEL, _MODEL_PATH, _DEVICE

    import torch

    requested = Path(model_path).expanduser() if model_path is not None else default_model_path()
    if _MODEL is not None and _MODEL_PATH == requested:
        return _MODEL
    path = ensure_model(requested)
    raw_threads = os.environ.get("JM_TORCH_THREADS", "")
    if raw_threads:
        torch.set_num_threads(max(1, int(raw_threads)))

    configured_device = os.environ.get("JM_LAMA_DEVICE", "auto").lower()
    if configured_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(configured_device)

    model = build_drunet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _MODEL = model
    _MODEL_PATH = path
    _DEVICE = device
    return model


def device():
    load_model()
    return _DEVICE
