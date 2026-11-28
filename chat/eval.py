"""Evaluate a checkpoint: validation loss/perplexity per source + multiple-choice zero-shot
benchmarks (HellaSwag, ARC-Easy, SciQ) scored by length-normalised log-likelihood.
    python chat/eval.py --model out/base_final.pt --bench hellaswag,arc_easy --limit 500
"""
import argparse
import math

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.config import ModelConfig
from microllm.data import MixLoader, load_sources
from microllm.model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokenizer", default="chat/tokenizer.json")
ap.add_argument("--sources", default="configs/sources.yaml")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--bench", default="", help="comma list: hellaswag,arc_easy,sciq")
ap.add_argument("--limit", type=int, default=500)
ap.add_argument("--val_batches", type=int, default=20)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(a.model, map_location="cpu")
cfg = ModelConfig(**ck["config"])
model = GPT(cfg); model.load_state_dict(ck["model"]); model.to(dev).eval()
tok = Tokenizer.from_file(a.tokenizer)


@torch.no_grad()
def seq_logprob(ctx, cont):
    ids = (ctx + cont)[-cfg.max_seq:]
    n = min(len(cont), len(ids) - 1)
    x = torch.tensor([ids[:-1]], device=dev)
    lp = F.log_softmax(model(x)[0][0].float(), -1)
    tgt = torch.tensor(ids[1:], device=dev)
    return lp[torch.arange(len(tgt)), tgt][-n:].sum().item(), n


def mc_eval(name):
    from datasets import load_dataset
    if name == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        items = ((e["ctx"], e["endings"], int(e["label"])) for e in ds)
    elif name == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        items = ((f"Question: {e['question']}\nAnswer:", [" " + t for t in e["choices"]["text"]],
                  e["choices"]["label"].index(e["answerKey"])) for e in ds)
    elif name == "sciq":
        ds = load_dataset("allenai/sciq", split="test")
        items = ((f"{e['support'].strip()}\nQuestion: {e['question']}\nAnswer:",
                  [" " + c for c in (e["distractor1"], e["distractor2"], e["distractor3"], e["correct_answer"])], 3)
                 for e in ds)
    else:
        raise ValueError(name)
    right = n = 0
    for ctx, ends, label in items:
        c = tok.encode(ctx).ids
        scores = []
        for e in ends:
            lp, L = seq_logprob(c, tok.encode(e).ids)
            scores.append(lp / max(1, len(e)))  # per-char normalisation (acc_norm)
        right += int(max(range(len(scores)), key=scores.__getitem__) == label); n += 1
        if n >= a.limit:
            break
    return right / n


try:
    srcs = load_sources(a.sources)
    for s in srcs:
        try:
            v = MixLoader([s], a.data_dir, cfg.max_seq // 2, seed=7, split="val")
        except FileNotFoundError:
            continue
        ls = []
        with torch.no_grad():
            for _ in range(a.val_batches):
                x, y = v.batch(8, dev); ls.append(model(x, y)[1].item())
        l = sum(ls) / len(ls)
        print(f"val[{s['name']}] loss {l:.3f} ppl {math.exp(l):.1f}")
except FileNotFoundError:
    pass
for b in filter(None, a.bench.split(",")):
    print(f"{b}: acc_norm {mc_eval(b):.3f}  (n<={a.limit}; random = chance)")
