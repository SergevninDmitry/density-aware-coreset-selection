"""Extract frozen foundation-model embeddings for a dataset and cache them.

Usage:
    python src/extract_embeddings.py --dataset cifar10 --model dinov2_s
    python src/extract_embeddings.py --dataset cifar10 --model clip_b32

Output (in data/embeddings/):
    {dataset}_{model}_{split}.npy   float32 (N, D)
    {dataset}_{split}_labels.npy    int64 (N,)
    {dataset}_{model}_meta.json     timing and settings
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import EMB_DIR, Timer, get_device
from data import load_arrays

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def build_model(name: str, device):
    """Return (forward_fn, mean, std, input_size)."""
    if name == "dinov2_s":
        from transformers import AutoModel

        model = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(device)

        def fwd(x):
            return model(pixel_values=x).pooler_output  # layer-normed CLS token

        return fwd, IMAGENET_MEAN, IMAGENET_STD, 224
    if name == "clip_b32":
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        model = model.eval().to(device)
        return model.encode_image, CLIP_MEAN, CLIP_STD, 224
    raise ValueError(f"unknown model {name!r}")


@torch.no_grad()
def embed(images_u8: np.ndarray, fwd, mean, std, size, device, batch_size: int) -> np.ndarray:
    """Resize on GPU (32 -> size), normalise, run the encoder. Returns float32 (N, D)."""
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out = []
    for i in tqdm(range(0, len(images_u8), batch_size), desc="embed"):
        x = torch.from_numpy(images_u8[i : i + batch_size]).to(device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp_(0, 1)
        x = (x - mean_t) / std_t
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = fwd(x)
        out.append(z.float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--model", default="dinov2_s", choices=["dinov2_s", "clip_b32"])
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    device = get_device()
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    (x_tr, y_tr), (x_te, y_te), _ = load_arrays(args.dataset)
    fwd, mean, std, size = build_model(args.model, device)

    meta = {"dataset": args.dataset, "model": args.model, "input_size": size, "device": str(device)}
    if device.type == "cuda":
        meta["gpu"] = torch.cuda.get_device_name(0)
    for split, x, y in [("train", x_tr, y_tr), ("test", x_te, y_te)]:
        with Timer() as t:
            z = embed(x, fwd, mean, std, size, device, args.batch_size)
        np.save(EMB_DIR / f"{args.dataset}_{args.model}_{split}.npy", z)
        np.save(EMB_DIR / f"{args.dataset}_{split}_labels.npy", y)
        meta[f"{split}_seconds"] = round(t.seconds, 2)
        meta[f"{split}_shape"] = list(z.shape)
        print(f"{split}: {z.shape} in {t.seconds:.1f}s")

    with open(EMB_DIR / f"{args.dataset}_{args.model}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
