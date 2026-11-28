"""Stage 1: train tokenizer, then stream + tokenise every source into uint16 shards.
Run on a CPU-only Kaggle session (no GPU quota used), then publish data/ as a Kaggle Dataset.
    python training/prep.py tokenizer
    python training/prep.py tokenize [--only name1,name2]
"""
import argparse
from tokenizers import Tokenizer
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.data import load_sources, train_tokenizer, prep_source

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["tokenizer", "tokenize"])
ap.add_argument("--sources", default="configs/sources.yaml")
ap.add_argument("--tokenizer", default="chat/tokenizer.json")
ap.add_argument("--vocab", type=int, default=16384)
ap.add_argument("--data_dir", default="data")
ap.add_argument("--only", default="")
a = ap.parse_args()

srcs = load_sources(a.sources)
if a.stage == "tokenizer":
    train_tokenizer(srcs, a.tokenizer, a.vocab)
else:
    tok = Tokenizer.from_file(a.tokenizer)
    for s in srcs:
        if a.only and s["name"] not in a.only.split(","):
            continue
        prep_source(s, tok, a.data_dir)

# HF streaming threads can keep the process alive after we stop reading (seen in v1).
import os, sys
sys.stdout.flush()
os._exit(0)
