"""Training / evaluation on a selected subset.

* resnet       ResNet-18 (CIFAR variant) from scratch. The whole subset lives in
               GPU memory and augmentation (random crop + flip) runs on the GPU,
               so CPU count does not bottleneck training.
* linear_probe Logistic regression on frozen embeddings: a seconds-fast sanity
               check of subset quality.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import Timer, get_device, set_seed

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# ---------------------------------------------------------------- model


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.short(x))


class ResNet18(nn.Module):
    """ResNet-18 for 32x32 inputs (3x3 stem, no max-pool)."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        layers, cin = [], 64
        for cout, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


# ---------------------------------------------------------------- data on GPU


def to_gpu_normalized(x_u8: np.ndarray, device) -> torch.Tensor:
    """uint8 (N,32,32,3) -> normalised float16 (N,3,32,32) on device."""
    x = torch.from_numpy(x_u8).to(device).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    return ((x - mean) / std).half()


def augment(x_pad: torch.Tensor, idx: torch.Tensor, crop: int = 32) -> torch.Tensor:
    """Random crop (from reflect-padded images) + horizontal flip, fully on GPU."""
    b, pad = len(idx), (x_pad.shape[-1] - crop)
    dev = x_pad.device
    dy = torch.randint(0, pad + 1, (b,), device=dev)
    dx = torch.randint(0, pad + 1, (b,), device=dev)
    ar = torch.arange(crop, device=dev)
    rows = (dy[:, None] + ar)[:, None, :, None]
    cols = (dx[:, None] + ar)[:, None, None, :]
    out = x_pad[idx[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None], rows, cols]
    flip = torch.rand(b, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate(model, x_test: torch.Tensor, y_test: torch.Tensor, n_classes: int, bs: int = 1000) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(x_test), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=x_test.is_cuda):
            preds.append(model(x_test[i : i + bs].contiguous(memory_format=torch.channels_last)).argmax(1))
    return _metrics(torch.cat(preds), y_test, n_classes)


def _metrics(pred: torch.Tensor, y: torch.Tensor, n_classes: int) -> dict:
    correct = (pred == y).float()
    per_class = torch.zeros(n_classes, device=y.device).scatter_add_(0, y, correct)
    per_class /= torch.bincount(y, minlength=n_classes).clamp_min(1)
    return {
        "test_acc": round(correct.mean().item() * 100, 3),
        "worst_class_acc": round(per_class.min().item() * 100, 3),
        "per_class_acc": [round(v * 100, 2) for v in per_class.tolist()],
    }


# ---------------------------------------------------------------- trainers


def train_resnet(x_train_u8, y_train, idx, x_test_u8, y_test, n_classes, cfg: dict, seed: int) -> dict:
    """Train ResNet-18 from scratch on x_train[idx]; report test metrics.

    cfg: schedule ("equal_steps" | "equal_epochs"), steps, epochs, batch_size, lr,
         weight_decay, label_smoothing
    """
    device = get_device()
    set_seed(seed)
    x = to_gpu_normalized(x_train_u8[idx], device)
    x_pad = F.pad(x.float(), (4, 4, 4, 4), mode="reflect").half()
    y = torch.from_numpy(y_train[idx]).to(device)
    xt = to_gpu_normalized(x_test_u8, device)
    yt = torch.from_numpy(y_test).to(device)

    n = len(idx)
    bs = min(cfg.get("batch_size", 256), n)
    steps_per_epoch = math.ceil(n / bs)
    if cfg.get("schedule", "equal_steps") == "equal_steps":
        total = int(cfg["steps"])
    else:
        total = int(cfg["epochs"]) * steps_per_epoch

    model = ResNet18(n_classes).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(
        model.parameters(), lr=cfg.get("lr", 0.1), momentum=0.9, nesterov=True,
        weight_decay=cfg.get("weight_decay", 5e-4),
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.get("lr", 0.1), total_steps=total, pct_start=0.15, anneal_strategy="linear"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))

    step = 0
    model.train()
    with Timer() as t:
        while step < total:
            perm = torch.randperm(n, device=device)
            for i in range(0, n, bs):
                if step >= total:
                    break
                b = perm[i : i + bs]
                xb = augment(x_pad, b).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = loss_fn(model(xb), y[b])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
    res = evaluate(model, xt, yt, n_classes)
    res.update({"train_seconds": round(t.seconds, 2), "train_steps": total,
                "epochs_equiv": round(total / steps_per_epoch, 2), "final_loss": round(loss.item(), 4)})
    return res


def train_linear_probe(emb_train, y_train, idx, emb_test, y_test, n_classes, cfg: dict, seed: int) -> dict:
    """Full-batch logistic regression on L2-normalised frozen embeddings."""
    device = get_device()
    set_seed(seed)

    def prep(e):
        e = torch.from_numpy(e).to(device)
        return e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)

    x, xt = prep(emb_train[idx]), prep(emb_test)
    y, yt = torch.from_numpy(y_train[idx]).to(device), torch.from_numpy(y_test).to(device)
    clf = nn.Linear(x.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=cfg.get("lr", 0.01), weight_decay=cfg.get("weight_decay", 1e-4))
    with Timer() as t:
        for _ in range(cfg.get("steps", 500)):
            loss = F.cross_entropy(clf(x * cfg.get("scale", 10.0)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        res = _metrics(clf(xt * cfg.get("scale", 10.0)).argmax(1), yt, n_classes)
    res["train_seconds"] = round(t.seconds, 2)
    return res
