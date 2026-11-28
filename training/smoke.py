"""End-to-end smoke test on CPU with synthetic local data (no downloads).
    python training/smoke.py
Checks: param count of the real config, tokenizer, shards, pretrain (+anneal/resume), SFT, chat.
"""
import io
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
import sft_prep
from microllm.config import ModelConfig, SPECIAL_TOKENS
from microllm.chat_format import encode_chat, normalize
from microllm.model import GPT

PY = sys.executable
tmp = Path(tempfile.mkdtemp(prefix="microllm_smoke_"))
env = dict(os.environ, WORK_DIR=str(tmp / "out"), PYTHONPATH=str(ROOT))


def run(*args):
    r = subprocess.run([PY, *args], cwd=ROOT, env=env, capture_output=True, text=True)
    print(r.stdout[-600:])
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


# 1. real config size
n = GPT(ModelConfig()).num_params()
print(f"real config params: {n/1e6:.2f}M")
assert 55e6 < n < 68e6, "param count outside 55-68M target"

# 2. tokenizer on random word soup
words = ["the", "model", "learns", "a", "cat", "sat", "on", "mat", "science", "water", "is", "wet"]
text = [" ".join(random.choices(words, k=40)) for _ in range(2000)]
tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(text, trainers.BpeTrainer(
    vocab_size=512, special_tokens=SPECIAL_TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(str(tmp / "tokenizer.json"))

# 3. fake shards + sources yaml
data = tmp / "data"
srcs = []
for name in ("a", "b"):
    (data / name).mkdir(parents=True)
    ids = np.array([i for t in text for i in tok.encode(t).ids + [0]], dtype=np.uint16)
    ids.tofile(data / name / "shard_0000.bin")
    srcs.append({"name": name, "path": "x", "config": None, "field": "text", "tokens": 1, "weight": 0.5})
yaml.safe_dump({"sources": srcs}, open(tmp / "sources.yaml", "w"))

common = ["--tiny", "--sources", str(tmp / "sources.yaml"), "--data_dir", str(data), "--seq", "64"]
# 4. pretrain: 20 steps, stop after 10 by max_hours? use two runs to test resume
run("training/pretrain.py", *common, "--total_tokens", "40960", "--batch_tokens", "2048", "--micro_bs", "8",
    "--warmup", "3", "--eval_every", "10", "--save_every", "10", "--decay_frac", "0.5",
    "--anneal_mix", "a=1.0", "--anneal_seq", "128")
assert (tmp / "out" / "base_final.pt").exists()
assert (tmp / "out" / "base_stable.pt").exists(), "pre-anneal snapshot missing"
# Extend training: resume from the pre-anneal snapshot with a LONGER target -> must continue, not restart.
import shutil
ext = tmp / "out_ext"; ext.mkdir()
shutil.copy(tmp / "out" / "base_stable.pt", ext / "base.pt")
env_ext = dict(env, WORK_DIR=str(ext))
r = subprocess.run([PY, "training/pretrain.py", *common, "--total_tokens", "81920", "--batch_tokens", "2048",
                    "--micro_bs", "8", "--warmup", "3", "--decay_frac", "0.5"],
                   cwd=ROOT, env=env_ext, capture_output=True, text=True)
print(r.stdout[-500:]); assert r.returncode == 0, r.stderr[-1500:]
assert "resumed from step 10" in r.stdout, "did not resume from the stable snapshot"
assert (ext / "base_final.pt").exists()
out = run("training/pretrain.py", *common, "--total_tokens", "40960", "--batch_tokens", "2048")
assert "pretraining finished" in out or "resumed" in out

# 5a. chat format: v4-style rows train only the marked turn, without reasoning or empty system prompt
say = lambda k: " ".join(random.choices(words, k=k))
row = {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "the cat"},
                    {"role": "assistant", "content": "a mat", "reasoning_content": "SECRET"},
                    {"role": "user", "content": "water"}, {"role": "assistant", "content": "is wet"}],
       "metadata": {"train_turns_mask": [False, False, False, False, True]}}
msgs = normalize(row, "nemotron")
assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
ids, labels = encode_chat(tok, msgs, 128)
assert "SECRET" not in tok.decode(ids, skip_special_tokens=False)
assert tok.decode([l for l in labels if l != -100]).strip() == "is wet", "only the marked turn is trained"
assert encode_chat(tok, msgs, len(ids) - 1) is None, "must not cut back to an unmarked turn"
plain = [{k: v for k, v in m.items() if k != "train"} for m in msgs]
assert encode_chat(tok, plain, len(ids) - 1) is not None, "unmarked formats trim to an earlier reply"

# 5b. piecewise reading returns every line exactly once, also across dropped connections
blob = tmp / "lines.jsonl"
lines = [("x" * random.randint(0, 40) + str(i)).encode() for i in range(300)]
blob.write_bytes(b"\n".join(lines))  # no trailing newline on purpose
size = blob.stat().st_size
for n in (1, 2, 7, 97, 400):
    got = [l for k in range(n) for l in sft_prep.jsonl_lines(str(blob), size, size * k // n, size * (k + 1) // n)]
    assert got == lines, f"split into {n} pieces lost or repeated lines"
real_open, real_sleep = sft_prep.open_at, sft_prep.time.sleep
sft_prep.open_at = lambda src, off: io.BytesIO(real_open(src, off).read(173))  # cuts off every 173 bytes
sft_prep.time.sleep = lambda s: None
got = [l for k in range(3) for l in sft_prep.jsonl_lines(str(blob), size, size * k // 3, size * (k + 1) // 3)]
sft_prep.open_at, sft_prep.time.sleep = real_open, real_sleep
assert got == lines, "reconnecting lost or repeated lines"

# 5c. SFT data prep from local files (jsonl + parquet), twice: the second run reuses the saved pieces
raw = tmp / "raw"; raw.mkdir()
with open(raw / "v4.jsonl", "w", encoding="utf-8") as f:
    for i in range(150):
        f.write(json.dumps({"messages": [{"role": "user", "content": f"{say(5)} {i}"},
                                         {"role": "assistant", "content": say(8)},
                                         {"role": "user", "content": say(4)},
                                         {"role": "assistant", "content": say(random.randint(3, 20))}],
                            "metadata": {"train_turns_mask": [False, False, False, True]}}) + "\n")
    f.write(json.dumps({"messages": [{"role": "user", "content": "你好" * 20},
                                     {"role": "assistant", "content": "你好" * 20}],
                        "metadata": {"train_turns_mask": [False, True]}}) + "\n")  # non-English: dropped
pq.write_table(pa.Table.from_pylist([{"question": f"{say(6)} {i}", "answer": say(10)} for i in range(150)]),
               raw / "qa.parquet")
yaml.safe_dump({"max_len": 128, "sources": [
    {"name": "v4", "files": str(raw / "v4.jsonl"), "format": "nemotron", "max_examples": 1000, "segments": 4},
    {"name": "qa", "files": str(raw / "qa.parquet"), "format": "qa", "max_examples": 100, "segments": 2}]},
    open(tmp / "sft.yaml", "w"))
prep = ["training/sft_prep.py", "--cfg", str(tmp / "sft.yaml"), "--tokenizer", str(tmp / "tokenizer.json"),
        "--out", str(tmp / "new_dir" / "sft.npz"), "--workers", "2"]
run(*prep)
def load_npz():
    with np.load(tmp / "new_dir" / "sft.npz") as z:  # close it: Windows cannot replace an open file
        return {k: z[k] for k in z.files}


d = load_npz()
assert np.bincount(d["src"]).tolist() == [150, 100] and d["offsets"][-1] == len(d["ids"]) == len(d["mask"])
assert "6 pieces, 6 already done" in run(*prep)
assert np.array_equal(d["ids"], load_npz()["ids"]), "prep is not deterministic"

# 5c2. more data: nothing from the first file may come back (150 v4 + 100 of 150 qa are used)
run("training/sft_prep_more.py", "--used", str(tmp / "new_dir" / "sft.npz"), "--cfg", str(tmp / "sft.yaml"),
    "--tokenizer", str(tmp / "tokenizer.json"), "--out", str(tmp / "more" / "sft2.npz"), "--workers", "2")
with np.load(tmp / "more" / "sft2.npz") as z:
    assert np.bincount(z["src"], minlength=2).tolist() == [0, 50], "must keep exactly the unused chats"

# 5d. SFT: stop after one step, resume, finish
sft = ["training/sft.py", "--base", str(tmp / "out" / "base_final.pt"), "--data", str(tmp / "new_dir" / "sft.npz"),
       "--epochs", "2", "--batch_tokens", "1024", "--micro_tokens", "512", "--warmup", "2",
       "--val_n", "8", "--eval_every", "4"]
assert "max_hours reached" in run(*sft, "--max_hours", "0.0000001")
out = run(*sft)
assert "resumed from step 1" in out and "SFT finished" in out and "val loss" in out
assert (tmp / "out" / "chat_model.pt").exists()

# 6. chat one-shot
run("chat/chat.py", "--model", str(tmp / "out" / "chat_model.pt"), "--tokenizer", str(tmp / "tokenizer.json"),
    "--prompt", "the cat", "--max_new", "20")


# 7. the repetition penalty never touches the prompt, only the reply's own tokens
class Fixed(GPT):  # always scores token 7 highest, token 8 second
    def forward(self, idx, targets=None):
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.c.vocab_size)
        logits[..., 7], logits[..., 8] = 10.0, 9.0
        return logits, None


reply = Fixed(ModelConfig(vocab_size=16, n_layer=1, d_model=8, n_head=2, n_kv_head=1, ffn_dim=8)).generate(
    torch.tensor([[7]]), 2, temperature=0, rep_penalty=2.0)[0].tolist()
assert reply == [7, 7, 8], f"penalty must skip the prompt and hit repeats inside the reply: {reply}"
print("SMOKE TEST PASSED", tmp)
