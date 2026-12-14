"""Env check: versions, GPU, DINOv2 forward pass."""

import time

import sklearn
import torch
import torchvision


def main():
    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | sklearn {sklearn.__version__}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if device == "cuda" else "cpu")

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
    x = torch.randn(64, 3, 224, 224, device=device)
    with torch.inference_mode():
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = model(x)
        if device == "cuda":
            torch.cuda.synchronize()
    assert feats.shape == (64, 384)
    print(f"DINOv2 OK: {64 / (time.perf_counter() - t0):.0f} img/s")


if __name__ == "__main__":
    main()
