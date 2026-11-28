"""Tokenise SFT chat data (teacher-written answers) into data/sft.npz with assistant-only masks.
    python training/sft_prep.py [--only smoltalk] [--workers 4]
Format (compact, ~3 bytes/token): ids uint16, mask uint8 (1 = train on this token), offsets int64 (N+1),
src uint8 (index into `names`).
Filters: usable chat ending on a trained assistant turn, mostly English, fits in max_len tokens,
exact-dedup on the prompts (system + user turns).

Sources are read in parallel pieces on all CPU cores. Each finished piece is saved in
data/sft_parts/, so re-running the same command only does the missing pieces.
"""
import argparse
import fnmatch
import glob
import hashlib
import http.client
import json
import math
import os
import random
import sys
import time
import urllib.request
from array import array
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.chat_format import encode_chat, normalize

MAX_CHARS_PER_TOKEN = 8  # a prompt+reply longer than max_len * this cannot fit: skip untokenised
TOK = None


# ---------------------------------------------------------------- reading
def open_at(src, offset):
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"Range": f"bytes={offset}-", "User-Agent": "sft-prep"})
        r = urllib.request.urlopen(req, timeout=120)
        if offset and r.status != 206:
            raise OSError(f"server ignored the Range request (status {r.status})")
        return r
    f = open(src, "rb")
    f.seek(offset)
    return f


def jsonl_lines(src, size, start, end, retries=8):
    """Lines that START inside [start, end). Reconnects after dropped connections."""
    pos = max(0, start - 1)  # one byte early, so a line starting exactly at `start` is kept
    skip = start > 0         # discard up to the first newline (belongs to the previous piece)
    buf, fails = b"", 0
    while True:
        try:
            with open_at(src, pos + len(buf)) as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    fails = 0
                    buf += chunk
                    i = 0
                    while (j := buf.find(b"\n", i)) >= 0:
                        if skip:
                            skip = False
                        elif pos + i >= end:
                            return
                        else:
                            yield buf[i:j]
                        i = j + 1
                    buf, pos = buf[i:], pos + i
                    if not skip and pos >= end:
                        return
            if pos + len(buf) < size:
                raise OSError("connection closed early")
            if buf and not skip and pos < end:
                yield buf  # last line without a trailing newline
            return
        except (OSError, http.client.HTTPException) as err:  # URL errors, timeouts, resets, cut-offs
            fails += 1
            if fails > retries:
                raise
            print(f"  read error ({err}); retry {fails}/{retries}", flush=True)
            time.sleep(min(60, 2 ** fails))


def iter_examples(task):
    if task["path"].endswith(".jsonl"):
        for line in jsonl_lines(task["path"], task["size"], task["start"], task["end"]):
            if line.strip():
                yield json.loads(line)
        return
    import pyarrow.parquet as pq
    path = task["path"]
    if task["repo"]:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(task["repo"], task["file"], repo_type="dataset")
    cols = ["question", "answer"] if task["format"] == "qa" else \
           ["conversations"] if task["format"] == "sharegpt" else \
           ["messages", "metadata"] if task["format"] == "nemotron" else ["messages"]
    table = pq.read_table(path, columns=cols)
    # random order: sources inside a file are often grouped in blocks
    idx = list(range(task["part"], table.num_rows, task["parts"]))
    random.Random(task["index"]).shuffle(idx)
    for k in range(0, len(idx), 1000):
        yield from table.take(idx[k:k + 1000]).to_pylist()


# ---------------------------------------------------------------- filtering / tokenising
def mostly_english(text):
    """False for other scripts (Chinese, Cyrillic, ...). Languages in plain Latin letters mostly pass."""
    if text.isascii():
        return True
    letters = sum(map(str.isalpha, text))
    non_ascii = sum(1 for c in text if c > "\x7f" and c.isalpha())
    return non_ascii <= 0.08 * max(1, letters)


def too_long(msgs, max_len):
    """True if even the shortest trainable prefix cannot fit."""
    chars = 0
    for m in msgs:
        chars += len(m["content"])
        if m["role"] == "assistant" and m.get("train", True):
            return chars > max_len * MAX_CHARS_PER_TOKEN
    return True


def init_worker(tok_path):
    global TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    TOK = Tokenizer.from_file(tok_path)


def run_task(task):
    t0 = time.time()
    ids, mask = array("H"), array("B")
    lens, keys = array("I"), array("Q")
    seen, scanned = set(), 0
    for ex in iter_examples(task):
        if len(lens) >= task["quota"]:
            break
        scanned += 1
        try:
            msgs = normalize(ex, task["format"])
        except (KeyError, TypeError, AttributeError):
            continue
        if not msgs or too_long(msgs, task["max_len"]):
            continue
        prompts = "\x00".join(m["content"] for m in msgs if m["role"] != "assistant").strip().lower()
        key = int.from_bytes(hashlib.md5(prompts.encode("utf-8", "replace")).digest()[:8], "little")
        if key in seen or not mostly_english(" ".join(m["content"] for m in msgs)):
            continue
        try:
            r = encode_chat(TOK, msgs, task["max_len"])
        except (UnicodeError, TypeError):  # lone surrogates cannot be tokenised
            continue
        if r is None:
            continue
        seen.add(key)
        ids.extend(r[0])
        mask.extend(int(l != -100) for l in r[1])
        lens.append(len(r[0]))
        keys.append(key)
    tmp = task["out"] + ".tmp.npz"
    np.savez(tmp, ids=np.frombuffer(ids, dtype=np.uint16), mask=np.frombuffer(mask, dtype=np.uint8),
             lens=np.frombuffer(lens, dtype=np.uint32), keys=np.frombuffer(keys, dtype=np.uint64),
             fingerprint=task["fingerprint"], scanned=scanned)
    os.replace(tmp, task["out"])
    return len(lens), scanned, time.time() - t0


# ---------------------------------------------------------------- planning / merging
def list_files(source):
    """-> [(file name, path or URL, size)]"""
    if not source.get("repo"):
        found = sorted(glob.glob(source["files"]))
        files = [(f, f, os.path.getsize(f)) for f in found]
    else:
        from huggingface_hub import HfApi, hf_hub_url
        tree = HfApi().list_repo_tree(source["repo"], repo_type="dataset", recursive=True)
        files = sorted((f.path, hf_hub_url(source["repo"], f.path, repo_type="dataset"), f.size)
                       for f in tree if hasattr(f, "size") and fnmatch.fnmatch(f.path, source["files"]))
    if not files:
        raise SystemExit(f"[{source['name']}] no files match {source['files']!r}")
    return files


def make_tasks(source, max_len, tok_md5, parts_dir):
    files = list_files(source)
    per_file = max(1, math.ceil(source.get("segments", len(files)) / len(files)))
    n = per_file * len(files)
    quota = math.ceil(source["max_examples"] * 1.02 / n)  # small surplus for cross-piece duplicates
    tasks = []
    for fi, (name, path, size) in enumerate(files):
        for k in range(per_file):
            index = fi * per_file + k
            t = {"source": source["name"], "format": source["format"], "repo": source.get("repo"),
                 "file": name, "path": path, "size": size, "part": k, "parts": per_file, "index": index,
                 "start": size * k // per_file, "end": size * (k + 1) // per_file,
                 "quota": quota, "max_len": max_len}
            t["fingerprint"] = hashlib.md5(json.dumps([t, tok_md5], sort_keys=True).encode()).hexdigest()
            t["out"] = str(parts_dir / f"{source['name']}_{index:03d}.npz")
            tasks.append(t)
    return tasks


def is_done(task):
    try:
        with np.load(task["out"]) as d:
            return str(d["fingerprint"]) == task["fingerprint"]
    except (OSError, ValueError, KeyError):
        return False


def merge(sources, tasks, out):
    seen, chosen, data = set(), [], []  # chosen: (data index, start, length, source index)
    for si, s in enumerate(sources):
        cand, scanned = [], 0
        for t in (t for t in tasks if t["source"] == s["name"]):
            with np.load(t["out"]) as d:
                lens, keys = d["lens"].astype(np.int64), d["keys"]
                data.append((d["ids"], d["mask"]))
                scanned += int(d["scanned"])
            start = 0
            for ln, key in zip(lens.tolist(), keys.tolist()):
                if key not in seen:
                    seen.add(key)
                    cand.append((len(data) - 1, start, ln, si))
                start += ln
        random.Random(0).shuffle(cand)
        cand = cand[:s["max_examples"]]
        tok = sum(c[2] for c in cand)
        trained = sum(int(data[c[0]][1][c[1]:c[1] + c[2]].sum()) for c in cand)
        print(f"  {s['name']}: {len(cand):,} examples (of {scanned:,} scanned), {tok/1e6:.1f}M tokens, "
              f"{trained/1e6:.1f}M trained", flush=True)
        chosen += cand
    if not chosen:
        raise SystemExit("no usable examples")
    random.Random(1).shuffle(chosen)
    ids = np.concatenate([data[d][0][a:a + n] for d, a, n, _ in chosen])
    mask = np.concatenate([data[d][1][a:a + n] for d, a, n, _ in chosen])
    offsets = np.concatenate([[0], np.cumsum([c[2] for c in chosen], dtype=np.int64)]).astype(np.int64)
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, ids=ids, mask=mask, offsets=offsets,
             src=np.array([c[3] for c in chosen], dtype=np.uint8), names=np.array([s["name"] for s in sources]))
    os.replace(tmp, out)
    print(f"saved {len(chosen):,} examples ({len(ids)/1e6:.1f}M tokens, "
          f"{int(mask.sum())/1e6:.1f}M trained) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/sft_sources.yaml")
    ap.add_argument("--tokenizer", default="chat/tokenizer.json")
    ap.add_argument("--out", default="data/sft.npz")
    ap.add_argument("--only", default="", help="comma-separated source names")
    ap.add_argument("--limit", type=int, default=0, help="cap examples per source (for tests)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.cfg))
    sources = [s for s in cfg["sources"] if not a.only or s["name"] in a.only.split(",")]
    if a.limit:
        sources = [dict(s, max_examples=min(s["max_examples"], a.limit)) for s in sources]
    out = Path(a.out)
    parts_dir = out.parent / (out.stem + "_parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    tok_md5 = hashlib.md5(Path(a.tokenizer).read_bytes()).hexdigest()
    tasks = [t for s in sources for t in make_tasks(s, cfg["max_len"], tok_md5, parts_dir)]
    todo = [t for t in tasks if not is_done(t)]
    print(f"{len(tasks)} pieces, {len(tasks) - len(todo)} already done, {a.workers} workers", flush=True)

    t0, failed = time.time(), []
    if todo:
        with ProcessPoolExecutor(a.workers, initializer=init_worker, initargs=(a.tokenizer,)) as pool:
            futures = {pool.submit(run_task, t): t for t in todo}
            for n, f in enumerate(as_completed(futures), 1):
                t = futures[f]
                try:
                    kept, scanned, secs = f.result()
                    print(f"[{n}/{len(todo)}] {t['source']} #{t['index']}: kept {kept:,} of {scanned:,} "
                          f"in {secs:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
                except Exception as err:  # keep going; the other pieces are still saved
                    failed.append(t)
                    print(f"[{n}/{len(todo)}] {t['source']} #{t['index']} FAILED: "
                          f"{type(err).__name__}: {str(err)[:200]}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} pieces failed; run the same command again to retry only those.")
    merge(sources, tasks, out)


if __name__ == "__main__":
    main()
