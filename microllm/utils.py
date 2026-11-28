import math
import os
import time
from pathlib import Path

import torch


def work_dir():
    d = os.environ.get("WORK_DIR") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "out")
    Path(d).mkdir(parents=True, exist_ok=True)
    return Path(d)


def wsd_lr(step, total, peak, warmup, decay_frac, min_ratio=0.0):
    """Warmup-Stable-Decay: flat peak LR, then a short linear decay for the anneal phase.
    Unlike cosine you can extend the stable phase / resume without redoing the schedule."""
    decay_start = int(total * (1 - decay_frac))
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < decay_start:
        return peak
    p = (step - decay_start) / max(1, total - decay_start)
    return peak * (min_ratio + (1 - min_ratio) * (1 - p))


def cosine_lr(step, total, peak, warmup, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def make_optimizer(model, lr, wd=0.1, betas=(0.9, 0.95), device_type="cpu"):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=(device_type == "cuda"))


def save_ckpt(path, model, opt, scaler, step, cfg, extra=None):
    raw = model.module if hasattr(model, "module") else model
    obj = {"model": raw.state_dict(), "opt": opt.state_dict() if opt else None,
           "scaler": scaler.state_dict() if scaler else None, "step": step,
           "config": cfg.to_dict(), "extra": extra or {}}
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic: a kill mid-save never corrupts the checkpoint


class Timer:
    def __init__(self, max_hours):
        self.t0 = time.time()
        self.max = max_hours * 3600 if max_hours else None

    def out_of_time(self):
        return self.max is not None and time.time() - self.t0 > self.max
