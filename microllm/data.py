"""Tokenizer training, streaming tokenisation to uint16 shards, and the train-time loader."""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

from .config import SPECIAL_TOKENS

SHARD_TOKENS = 100_000_000


def load_sources(path="configs/sources.yaml"):
    return yaml.safe_load(open(path))["sources"]


def _stream(src):
    from datasets import load_dataset
    kw = dict(split="train", streaming=True)
    if src.get("config"):
        return load_dataset(src["path"], src["config"], **kw)
    return load_dataset(src["path"], **kw)


def train_tokenizer(sources, out="chat/tokenizer.json", vocab_size=16384, docs_per_source=20000,
                    max_chars=20000):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

    # Materialise docs BEFORE training. Feeding the Rust trainer from a live HF streaming
    # generator made the process die silently on Kaggle; a plain list trains fine (~1GB RAM).
    docs = []
    for s in sources:
        for i, ex in enumerate(_stream(s)):
            if i >= docs_per_source:
                break
            docs.append(ex[s["field"]][:max_chars])  # cap doc size too
        print(f"[tokenizer] {s['name']}: {len(docs):,} docs total", flush=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(docs, trainer)
    tok.save(out)
    return tok


def prep_source(src, tok, data_dir="data", max_chars=20000):
    """Resumable: state.json records docs consumed + shards written."""
    d = Path(data_dir) / src["name"]
    d.mkdir(parents=True, exist_ok=True)
    state_f = d / "state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else {"docs": 0, "tokens": 0, "shard": 0}
    if st["tokens"] >= src["tokens"]:
        print(f"[{src['name']}] done ({st['tokens']:,} tokens)")
        return
    eos = tok.token_to_id("<|endoftext|>")
    ds = _stream(src)
    if st["docs"]:
        ds = ds.skip(st["docs"])
    buf, buf_n = [], 0

    def flush():
        nonlocal buf, buf_n
        if not buf_n:
            return
        arr = np.fromiter((t for b in buf for t in b), dtype=np.uint16, count=buf_n)
        arr.tofile(d / f"shard_{st['shard']:04d}.bin")
        st["tokens"] += buf_n
        st["shard"] += 1
        state_f.write_text(json.dumps(st))
        print(f"[{src['name']}] shard {st['shard']} -> {st['tokens']:,}/{src['tokens']:,} tokens")
        buf, buf_n = [], 0

    batch = []
    for ex in ds:
        batch.append(ex[src["field"]][:max_chars])
        st["docs"] += 1
        if len(batch) == 512:
            for enc in tok.encode_batch(batch):
                ids = enc.ids + [eos]
                buf.append(ids)
                buf_n += len(ids)
            batch = []
            if buf_n >= SHARD_TOKENS:
                flush()
            if st["tokens"] + buf_n >= src["tokens"]:
                break
    flush()


class MixLoader:
    """Samples random (seq+1)-token windows from per-source memmaps by weight."""

    VAL_FRAC = 0.01  # last 1% of every shard is held out for validation

    def __init__(self, sources, data_dir="data", seq_len=512, seed=0, weights=None,
                 split="train"):
        self.seq = seq_len
        self.split = split
        self.rng = random.Random(seed)
        self.maps, self.w, self.names = [], [], []
        for s in sources:
            files = sorted((Path(data_dir) / s["name"]).glob("shard_*.bin"))
            if not files:
                continue
            self.maps.append([np.memmap(f, dtype=np.uint16, mode="r") for f in files])
            self.w.append((weights or {}).get(s["name"], s["weight"]))
            self.names.append(s["name"])
        if not self.maps:
            raise FileNotFoundError(f"no shards under {data_dir}; run prep first")

    def batch(self, bs, device="cpu"):
        import torch
        xs, ys = [], []
        for _ in range(bs):
            shards = self.rng.choices(self.maps, weights=self.w)[0]
            m = self.rng.choice(shards)
            cut = int(len(m) * (1 - self.VAL_FRAC))
            lo, hi = (0, cut) if self.split == "train" else (cut, len(m))
            i = self.rng.randrange(lo, max(lo + 1, hi - self.seq - 1))
            w = np.asarray(m[i:i + self.seq + 1], dtype=np.int64)
            xs.append(w[:-1]); ys.append(w[1:])
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        return x, y
