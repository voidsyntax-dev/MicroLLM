"""2-process (DDP, gloo/CPU) smoke test: catches multi-GPU hangs without spending GPU hours.
    python training/ddp_smoke.py        (Linux/macOS; on Windows gloo can't resolve the hostname here)
Runs pretrain.py with 2 ranks, eval + anneal + snapshot + resume. Fails if it hangs (timeout).
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="microllm_ddp_"))
data = tmp / "data"
srcs = []
rng = np.random.default_rng(0)
for name in ("a", "b"):
    (data / name).mkdir(parents=True)
    rng.integers(0, 500, 200_000, dtype=np.uint16).tofile(data / name / "shard_0000.bin")
    srcs.append({"name": name, "path": "x", "config": None, "field": "text", "tokens": 1, "weight": 0.5})
yaml.safe_dump({"sources": srcs}, open(tmp / "sources.yaml", "w"))

base = [sys.executable, "training/pretrain.py",
        "--tiny", "--sources", str(tmp / "sources.yaml"), "--data_dir", str(data), "--seq", "64",
        "--micro_bs", "4", "--batch_tokens", "2048", "--warmup", "2", "--decay_frac", "0.5",
        "--eval_every", "2", "--save_every", "4", "--name", "dd"]
_port = [29561]


def run(extra, work, timeout=180):
    """Launch 2 ranks by hand (torchrun's rendezvous is flaky on Windows); kill both on a hang."""
    _port[0] += 1
    procs = []
    for rank in (0, 1):
        env = dict(os.environ, WORK_DIR=str(work), PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1",
                   RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(_port[0]), USE_LIBUV="0",
                   GLOO_SOCKET_IFNAME=os.environ.get("GLOO_SOCKET_IFNAME", "Loopback Pseudo-Interface 1"))
        procs.append(subprocess.Popen(base + extra, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True))
    try:
        outs = [p.communicate(timeout=timeout)[0] for p in procs]
    except subprocess.TimeoutExpired:
        for p in procs:
            p.kill()
        outs = [p.communicate()[0] for p in procs]
        print(outs[0][-700:])
        raise SystemExit(f"HANG: ranks did not finish within {timeout}s (deadlock)")
    print(outs[0][-700:])
    assert all(p.returncode == 0 for p in procs), outs[1][-1500:] + outs[0][-1500:]
    return outs[0]


w1, w2 = tmp / "w1", tmp / "w2"
out = run(["--total_tokens", "32768", "--anneal_seq", "128"], w1)  # 16 steps; eval every 2; anneal at 8
assert "val_loss" in out and "pre-anneal snapshot" in out or (w1 / "dd_stable.pt").exists()
assert (w1 / "dd_stable.pt").exists() and (w1 / "dd_final.pt").exists()
w2.mkdir()
shutil.copy(w1 / "dd_stable.pt", w2 / "dd.pt")
out = run(["--total_tokens", "65536"], w2)  # extend: must resume from the snapshot step
assert "resumed from step 8" in out, out
print("DDP SMOKE TEST PASSED", tmp)
