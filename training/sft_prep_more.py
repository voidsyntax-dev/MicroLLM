"""Prepare MORE chat data, skipping chats whose system + user turns are already in an earlier sft.npz.
    python training/sft_prep_more.py --used old/sft.npz --cfg configs/sft_sources2.yaml --out data/sft2.npz
All other options are those of sft_prep.py.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import sft_prep
from microllm.chat_format import IM_END, IM_START, encode_chat

BASE_INIT = sft_prep.init_worker
USED = set()


def prompt_key(ids, start, end, asst):
    """Hash of every non-assistant turn of one encoded chat."""
    ids = np.asarray(ids, dtype=np.uint16)
    h = hashlib.md5()
    for i, j in zip(np.flatnonzero(ids == start), np.flatnonzero(ids == end)):
        if not np.array_equal(ids[i + 1:i + 1 + len(asst)], asst):
            h.update(ids[i:j].tobytes())
    return int.from_bytes(h.digest()[:8], "little")


def marks(tok):
    return (tok.token_to_id(IM_START), tok.token_to_id(IM_END),
            np.array(tok.encode("assistant").ids, dtype=np.uint16))


def keys_of(path, tok):
    with np.load(path) as d:
        ids, off = d["ids"], d["offsets"]
    m = marks(tok)
    return np.unique(np.array([prompt_key(ids[off[i]:off[i + 1]], *m) for i in range(len(off) - 1)],
                              dtype=np.uint64))


def encode_unused(tok, msgs, max_len):
    r = encode_chat(tok, msgs, max_len)
    return None if r is None or prompt_key(r[0], *marks(tok)) in USED else r


def init_worker(tok_path):
    BASE_INIT(tok_path)
    USED.update(np.load(os.environ["SFT_USED_KEYS"]).tolist())
    sft_prep.encode_chat = encode_unused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--used", required=True)
    ap.add_argument("--tokenizer", default="chat/tokenizer.json")
    ap.add_argument("--out", default="data/sft2.npz")
    a, rest = ap.parse_known_args()
    tok = Tokenizer.from_file(a.tokenizer)
    used = keys_of(a.used, tok)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    key_file = out.parent / (out.stem + "_used_keys.npy")
    np.save(key_file, used)
    os.environ["SFT_USED_KEYS"] = str(key_file)
    print(f"skipping {len(used):,} prompts of the earlier data", flush=True)
    sft_prep.init_worker = init_worker
    sys.argv = [sys.argv[0], "--tokenizer", a.tokenizer, "--out", a.out, *rest]
    sft_prep.main()
    both = len(np.intersect1d(used, keys_of(a.out, tok)))
    assert both == 0, f"{both} chats repeat the earlier data"
    print("check passed: no chat repeats the earlier data", flush=True)


if __name__ == "__main__":
    main()
