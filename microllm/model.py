"""Decoder-only transformer: RoPE, RMSNorm, GQA, QK-norm, SwiGLU, tied embeddings."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def build_rope(head_dim, max_seq, base):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)  # (T, hd/2)


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd); cos/sin: (T, hd/2)
    x1, x2 = x[..., ::2].float(), x[..., 1::2].float()
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.nh, self.nkv = c.n_head, c.n_kv_head
        self.hd = c.d_model // c.n_head
        self.wq = nn.Linear(c.d_model, self.nh * self.hd, bias=False)
        self.wk = nn.Linear(c.d_model, self.nkv * self.hd, bias=False)
        self.wv = nn.Linear(c.d_model, self.nkv * self.hd, bias=False)
        self.wo = nn.Linear(self.nh * self.hd, c.d_model, bias=False)
        self.qn = RMSNorm(self.hd) if c.qk_norm else nn.Identity()
        self.kn = RMSNorm(self.hd) if c.qk_norm else nn.Identity()

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = self.qn(q), self.kn(k)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        if self.nkv != self.nh:
            rep = self.nh // self.nkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(c.d_model, c.ffn_dim, bias=False)
        self.w3 = nn.Linear(c.d_model, c.ffn_dim, bias=False)
        self.w2 = nn.Linear(c.ffn_dim, c.d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.attn, self.mlp = Attention(c), SwiGLU(c)

    def forward(self, x, cos, sin, attn_mask=None):
        x = x + self.attn(self.n1(x), cos, sin, attn_mask)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.head.weight = self.tok.weight
        cos, sin = build_rope(c.d_model // c.n_head, c.max_seq, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        # scaled init for residual output projections
        for n, p in self.named_parameters():
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, z_loss=0.0, ignore_index=-100):
        x = self.tok(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits, None
        lf = logits.float()
        loss = F.cross_entropy(lf.view(-1, lf.size(-1)), targets.view(-1),
                               ignore_index=ignore_index)
        if z_loss > 0:  # keeps logits bounded -> stable fp16
            loss = loss + z_loss * lf.logsumexp(-1).pow(2).mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.6, top_p=0.9,
                 rep_penalty=1.1, stop_ids=()):
        """The repetition penalty covers only the last 128 generated tokens, never the prompt:
        answers often have to repeat words or digits from the question."""
        start = idx.shape[1]
        for _ in range(max_new):
            ctx = idx[:, -self.c.max_seq:]
            logits, _ = self(ctx)
            logits = logits[:, -1].float()
            if rep_penalty != 1.0:
                for t in set(idx[0, start:].tolist()[-128:]):
                    logits[0, t] = logits[0, t] / rep_penalty if logits[0, t] > 0 \
                        else logits[0, t] * rep_penalty
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, -1)
                sp, si = probs.sort(descending=True)
                keep = sp.cumsum(-1) - sp < top_p
                sp = sp * keep
                sp = sp / sp.sum(-1, keepdim=True)
                nxt = si.gather(-1, torch.multinomial(sp, 1))
            idx = torch.cat([idx, nxt], 1)
            if nxt.item() in stop_ids:
                break
        return idx
