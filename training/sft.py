"""Stage 3: supervised fine-tuning on teacher-written chats (loss on trained assistant tokens only).
    torchrun --standalone --nproc_per_node=2 training/sft.py --base base_final.pt --max_hours 4
Chats of similar length are batched together, filled up to a token budget, so little compute goes to
padding. Resumable: re-run the same command (same batch settings and number of GPUs).
"""
import argparse
import contextlib
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.config import ModelConfig
from microllm.model import GPT
from microllm.utils import Timer, cosine_lr, make_optimizer, save_ckpt, work_dir

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="base_final.pt")
ap.add_argument("--data", default="data/sft.npz")
ap.add_argument("--epochs", type=float, default=1)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--batch_tokens", type=int, default=65536, help="global padded tokens per step")
ap.add_argument("--micro_tokens", type=int, default=6144, help="padded tokens per forward pass per GPU")
ap.add_argument("--val_n", type=int, default=-1, help="chats held out for validation (-1: 1%%, max 1000)")
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--save_minutes", type=float, default=18)
ap.add_argument("--max_hours", type=float, default=0)
ap.add_argument("--name", default="chat")
a = ap.parse_args()

ddp = int(os.environ.get("RANK", -1)) != -1
rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
local = int(os.environ.get("LOCAL_RANK", 0))
dev_type = "cuda" if torch.cuda.is_available() else "cpu"
device = f"cuda:{local}" if dev_type == "cuda" else "cpu"
if ddp:
    from datetime import timedelta
    dist.init_process_group("nccl" if dev_type == "cuda" else "gloo", timeout=timedelta(minutes=60))
    if dev_type == "cuda":
        torch.cuda.set_device(local)
master = rank == 0
use_bf16 = dev_type == "cuda" and torch.cuda.get_device_capability()[0] >= 8  # T4 (sm75): fp16
amp_dtype = torch.bfloat16 if (use_bf16 or dev_type == "cpu") else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(dev_type == "cuda" and not use_bf16))

# ---------------------------------------------------------------- data
with np.load(a.data) as _d:
    IDS, MASK, OFF = _d["ids"], _d["mask"], _d["offsets"]  # flat uint16 ids, 0/1 mask, N+1 offsets
N = len(OFF) - 1
LEN = np.diff(OFF) - 1  # model input length of each chat
val_n = min(1000, N // 100) if a.val_n < 0 else a.val_n  # first chats (the file is already shuffled)
accum = max(1, round(a.batch_tokens / (a.micro_tokens * world)))  # forward passes per GPU per step
group = accum * world


def pack(idx):
    """Greedy micro-batches of length-sorted chats, each at most micro_tokens padded tokens."""
    micros, cur = [], []
    for i, n in zip(idx.tolist(), LEN[idx].tolist()):
        if cur and (len(cur) + 1) * n > a.micro_tokens:
            micros.append(cur); cur = []
        cur.append(i)
    if cur:
        micros.append(cur)
    return micros


def plan_epoch(epoch):
    """-> list of steps, each a list of `group` micro-batches. Identical on every rank."""
    rng = np.random.default_rng(1000 + epoch)
    idx = rng.permutation(np.arange(val_n, N))
    micros = []
    for p in range(0, len(idx), 4096):  # sort by length inside random pools
        chunk = idx[p:p + 4096]
        micros += pack(chunk[np.argsort(LEN[chunk], kind="stable")])
    order = rng.permutation(len(micros))
    return [[micros[j] for j in order[s:s + group]] for s in range(0, len(order) - group + 1, group)]


plan = [s for e in range(math.ceil(a.epochs)) for s in plan_epoch(e)]
total = round(len(plan) * a.epochs / math.ceil(a.epochs))
assert total > 0, f"not enough data for one step of {group} micro-batches; lower --batch_tokens"


def collate(ix):
    L = int(LEN[ix].max())
    x = torch.zeros(len(ix), L, dtype=torch.long)
    y = torch.full((len(ix), L), -100, dtype=torch.long)
    for r, i in enumerate(ix):
        s, e = int(OFF[i]), int(OFF[i + 1])
        ids = IDS[s:e].astype(np.int64)
        lab = np.where(MASK[s:e] == 1, ids, -100)  # train only where mask is set
        n = e - s - 1
        x[r, :n] = torch.from_numpy(ids[:-1]); y[r, :n] = torch.from_numpy(lab[1:])
    return x.to(device), y.to(device)


def trained_tokens(micro):
    return sum(int(MASK[OFF[i] + 1:OFF[i + 1]].sum()) for i in micro)


# ---------------------------------------------------------------- model
out = work_dir()
base_path = a.base if os.path.exists(a.base) else out / a.base
ck = torch.load(base_path, map_location="cpu")
cfg = ModelConfig(**ck["config"])
assert LEN.max() <= cfg.max_seq, f"data has chats of {LEN.max()} tokens, model max_seq is {cfg.max_seq}"
model = GPT(cfg); model.load_state_dict(ck["model"]); model.to(device)
del ck
opt = make_optimizer(model, a.lr, wd=0.0, device_type=dev_type)
settings = {"chats": N, "val_n": val_n, "batch_tokens": a.batch_tokens, "micro_tokens": a.micro_tokens,
            "world": world, "epochs": a.epochs}
step = 0
ckpt_path = out / f"{a.name}_resume.pt"
if ckpt_path.exists():
    r = torch.load(ckpt_path, map_location=device)
    old = r["extra"]
    assert old == settings, f"resume settings differ: checkpoint {old} vs now {settings}"
    model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); step = r["step"]
    if r["scaler"] and scaler.is_enabled():
        scaler.load_state_dict(r["scaler"])
    del r
    if master:
        print(f"resumed from step {step}", flush=True)
raw = model
if ddp:  # the only buffers are the fixed RoPE tables: nothing to broadcast
    model = DDP(model, device_ids=[local] if dev_type == "cuda" else None, broadcast_buffers=False)
if master:
    print(f"{N:,} chats ({len(IDS)/1e6:.1f}M tokens), {val_n} held out | {total} steps, {a.epochs} epoch(s), "
          f"{accum} x {a.micro_tokens} tokens per GPU per step, {world} GPU(s) | base {base_path}", flush=True)


@torch.no_grad()
def evaluate():
    tot, n = 0.0, 0
    idx = np.arange(val_n)
    for micro in pack(idx[np.argsort(LEN[idx], kind="stable")]):
        x, y = collate(micro)
        k = int((y != -100).sum())
        if k:
            with torch.autocast(dev_type, dtype=amp_dtype):
                _, loss = raw(x, y)  # not the DDP wrapper: only rank 0 evaluates
            tot += loss.item() * k; n += k
    return tot / max(1, n)


def checkpoint():
    save_ckpt(ckpt_path, raw, opt, scaler if scaler.is_enabled() else None, step, cfg, extra=settings)
    print(f"checkpoint saved at step {step}", flush=True)


# ---------------------------------------------------------------- train
timer = Timer(a.max_hours); model.train()
t0 = last_save = time.time()
start_step, padded_done = step, 0
while step < total:
    micros = plan[step]
    n_step = sum(trained_tokens(m) for m in micros)  # whole step, all GPUs
    for g in opt.param_groups:
        g["lr"] = cosine_lr(step, total, a.lr, a.warmup, 0.05)
    acc = torch.zeros(2, device=device)  # [loss, stop flag]
    mine = micros[rank::world]
    for j, micro in enumerate(mine):
        x, y = collate(micro)
        k = (y != -100).sum()
        with (model.no_sync() if ddp and j < len(mine) - 1 else contextlib.nullcontext()):
            with torch.autocast(dev_type, dtype=amp_dtype):
                _, loss = model(x, y)
            part = loss * k / n_step  # every trained token of the step weighs the same
            scaler.scale(part * world).backward()  # DDP averages over GPUs
        acc[0] += part.detach()
    padded_done += sum(len(m) * int(LEN[m].max()) for m in micros)
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
    acc[1] = float(timer.out_of_time())
    if ddp:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    stop = acc[1].item() > 0
    done = step - start_step
    if master and (done in (1, 5) or step % 20 == 0 or step == total):
        dt = time.time() - t0
        print(f"step {step}/{total} loss {acc[0].item():.4f} lr {opt.param_groups[0]['lr']:.2e} "
              f"{padded_done/dt/1e3:.1f}k tok/s {dt:.0f}s, about {(total-step)*dt/done/3600:.2f} h left",
              flush=True)
    if master and val_n and (step % a.eval_every == 0 or step == total):
        print(f"step {step} val loss {evaluate():.4f}", flush=True)
        model.train()
    if master and (stop or time.time() - last_save >= a.save_minutes * 60):
        checkpoint(); last_save = time.time()
    if stop:
        if master:
            print("max_hours reached; re-run to resume.", flush=True)
        break

if master and step >= total:
    save_ckpt(out / f"{a.name}_model.pt", raw, None, None, step, cfg)
    print(f"SFT finished -> {out / (a.name + '_model.pt')}", flush=True)
if ddp:
    dist.destroy_process_group()
