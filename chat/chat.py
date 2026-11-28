"""Interactive multi-turn chat (CPU is fine).
    python chat/chat.py [--model chat/chat_model.pt] [--tokenizer chat/tokenizer.json]
Commands: /reset clears history, empty line or Ctrl+C quits.
"""
import argparse
import torch
from tokenizers import Tokenizer

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for microllm/
from microllm.chat_format import prompt_ids
from microllm.config import ModelConfig
from microllm.model import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="chat/chat_model.pt")
ap.add_argument("--tokenizer", default="chat/tokenizer.json")
ap.add_argument("--temp", type=float, default=0.5)
ap.add_argument("--top_p", type=float, default=0.9)
ap.add_argument("--rep", type=float, default=1.15)
ap.add_argument("--max_new", type=int, default=256)
ap.add_argument("--system", default="")
ap.add_argument("--prompt", default="", help="one-shot mode")
a = ap.parse_args()

tok = Tokenizer.from_file(a.tokenizer)
ck = torch.load(a.model, map_location="cpu")
model = GPT(ModelConfig(**ck["config"])); model.load_state_dict(ck["model"]); model.eval()
stop = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}


def reply(history):
    ids = prompt_ids(tok, history)
    ids = ids[-(model.c.max_seq - a.max_new):]
    out = model.generate(torch.tensor([ids]), a.max_new, a.temp, a.top_p, a.rep, stop)
    new = out[0, len(ids):].tolist()
    new = [t for t in new if t not in stop]
    return tok.decode(new).strip()


base = [{"role": "system", "content": a.system}] if a.system else []
if a.prompt:
    print(reply(base + [{"role": "user", "content": a.prompt}]))
else:
    hist = list(base)
    while True:
        try:
            u = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not u:
            break
        if u == "/reset":
            hist = list(base); print("(history cleared)"); continue
        hist.append({"role": "user", "content": u})
        r = reply(hist); print("bot>", r)
        hist.append({"role": "assistant", "content": r})
