"""Stage 2: pretraining. Single GPU/CPU:  python training/pretrain.py
Multi-GPU (Kaggle 2xT4):  torchrun --standalone --nproc_per_node=2 training/pretrain.py --max_hours 8
Re-run the same command to resume. WSD schedule; final `decay_frac` of steps is the ANNEAL phase,
where you can switch to a higher-quality mix (--anneal_mix) and longer context (--anneal_seq).
"""
import argparse
import contextlib
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.config import ModelConfig, TINY
from microllm.data import MixLoader, load_sources
from microllm.model import GPT
from microllm.utils import Timer, make_optimizer, save_ckpt, wsd_lr, work_dir

ap = argparse.ArgumentParser()
ap.add_argument("--tiny", action="store_true", help="CPU smoke-test config")
ap.add_argument("--sources", default="configs/sources.yaml")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--total_tokens", type=float, default=6e9)
ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--micro_bs", type=int, default=12, help="sequences per GPU per micro-step (T4 15GB: 32 OOMs)")
ap.add_argument("--batch_tokens", type=int, default=262144, help="global tokens per optimizer step")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--decay_frac", type=float, default=0.15)
ap.add_argument("--anneal_mix", default="", help="e.g. fineweb_edu=0.3,cosmopedia=0.4,wikipedia=0.15,math=0.1,code=0.05")
ap.add_argument("--anneal_seq", type=int, default=0)
ap.add_argument("--z_loss", type=float, default=1e-4)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--save_every", type=int, default=500)
ap.add_argument("--save_minutes", type=float, default=18, help="also checkpoint every N minutes (0=off)")
ap.add_argument("--max_hours", type=float, default=0)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--name", default="base")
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
torch.manual_seed(1337)

# T4 has no bf16 -> fp16 + GradScaler. Newer GPUs: bf16, no scaler needed.
# NB: torch.cuda.is_bf16_supported() is True on T4 (emulated, very slow) -> require real hardware (sm80+)
use_bf16 = dev_type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
amp_dtype = torch.bfloat16 if (use_bf16 or dev_type == "cpu") else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(dev_type == "cuda" and not use_bf16))

cfg = TINY if a.tiny else ModelConfig()
out = work_dir(); ckpt_path = out / f"{a.name}.pt"
sources = load_sources(a.sources)

model = GPT(cfg).to(device)
if master:
    print(f"params: {model.num_params()/1e6:.1f}M | dtype {amp_dtype} | world {world}", flush=True)
opt = make_optimizer(model, a.lr, device_type=dev_type)
step = 0
if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    if ck["scaler"] and scaler.is_enabled():
        scaler.load_state_dict(ck["scaler"])
    step = ck["step"]
    if master:
        print(f"resumed from step {step}", flush=True)
raw = model
if a.compile and dev_type == "cuda":
    model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[local] if dev_type == "cuda" else None)

total_steps = int(a.total_tokens // a.batch_tokens)
decay_start = int(total_steps * (1 - a.decay_frac))


def make_loaders(seq, mix):
    w = {k: float(v) for k, v in (kv.split("=") for kv in mix.split(","))} if mix else None
    tr = MixLoader(sources, a.data_dir, seq, seed=step * 7919 + rank * 104729 + 1, weights=w)
    va = MixLoader(sources, a.data_dir, seq, seed=123, weights=w, split="val")
    return tr, va


def phase(step):  # (seq, mix)
    if step >= decay_start:
        return (a.anneal_seq or a.seq), a.anneal_mix
    return a.seq, ""


cur = phase(step)
train, val = make_loaders(*cur)


def micro_and_accum(seq):
    mb = max(1, a.micro_bs * a.seq // seq)  # keep memory constant when seq grows
    accum = max(1, a.batch_tokens // (mb * seq * world))
    return mb, accum


@torch.no_grad()
def evaluate(n=20):
    model.eval(); ls = []
    mb, _ = micro_and_accum(cur[0])
    for _ in range(n):
        x, y = val.batch(mb, device)
        with torch.autocast(dev_type, dtype=amp_dtype):
            # IMPORTANT: use the raw module, not the DDP wrapper. Only rank 0 evaluates, and a DDP
            # forward does a cross-rank buffer broadcast -> rank 0 would wait forever (deadlock).
            _, l = raw(x, y)
        ls.append(l.item())
    model.train()
    return sum(ls) / len(ls)


timer = Timer(a.max_hours)
t0 = time.time(); tok_seen = 0
last_save = t0
model.train()
while step < total_steps:
    if phase(step) != cur:  # entered the anneal phase
        cur = phase(step); train, val = make_loaders(*cur)
        if master:
            print(f"== anneal phase at step {step}: seq={cur[0]} mix={cur[1] or 'default'}", flush=True)
            # Snapshot at peak LR, BEFORE the anneal: lets you extend training later (WSD) by
            # resuming from <name>_stable.pt with a bigger --total_tokens, with no LR jump.
            save_ckpt(out / f"{a.name}_stable.pt", raw, opt, scaler if scaler.is_enabled() else None, step, cfg)
            print(f"   saved pre-anneal snapshot {a.name}_stable.pt (step {step}, "
                  f"{step * a.batch_tokens / 1e9:.2f}B tokens)", flush=True)
    seq, _ = cur
    mb, accum = micro_and_accum(seq)
    lr = wsd_lr(step, total_steps, a.lr, a.warmup, a.decay_frac)
    for g in opt.param_groups:
        g["lr"] = lr
    loss_acc = 0.0
    for i in range(accum):
        x, y = train.batch(mb, device)
        skip_sync = ddp and i < accum - 1  # only all-reduce grads on the last micro-step
        with (model.no_sync() if skip_sync else contextlib.nullcontext()):
            with torch.autocast(dev_type, dtype=amp_dtype):
                _, loss = model(x, y, z_loss=a.z_loss)
            scaler.scale(loss / accum).backward()
        loss_acc += loss.item() / accum
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    step += 1; tok_seen += mb * seq * accum * world

    if master and step % 20 == 0:
        dt = time.time() - t0
        print(f"step {step}/{total_steps} loss {loss_acc:.4f} lr {lr:.2e} gn {gn:.2f} "
              f"{tok_seen/dt/1e3:.1f}k tok/s", flush=True)
    if master and step % a.eval_every == 0:
        print(f"== step {step} val_loss {evaluate():.4f}", flush=True)
    stop = torch.tensor([int(timer.out_of_time())], device=device)
    if ddp:
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
    due = a.save_minutes > 0 and time.time() - last_save >= a.save_minutes * 60
    if master and (due or step % a.save_every == 0 or stop.item() or step == total_steps):
        save_ckpt(ckpt_path, raw, opt, scaler if scaler.is_enabled() else None, step, cfg)
        last_save = time.time()
        print(f"checkpoint saved at step {step}", flush=True)
    if stop.item():
        if master:
            print(f"max_hours reached; checkpoint saved at step {step}. Re-run to resume.", flush=True)
        break

if master and step >= total_steps:
    save_ckpt(out / f"{a.name}_final.pt", raw, None, None, step, cfg)
    print("pretraining finished", flush=True)
if ddp:
    dist.destroy_process_group()
