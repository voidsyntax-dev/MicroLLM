"""Model + training configuration."""
from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    n_layer: int = 18
    d_model: int = 512
    n_head: int = 8
    n_kv_head: int = 4          # GQA: fewer KV heads -> fewer params, smaller KV cache
    ffn_dim: int = 1408         # SwiGLU hidden size (~2.75 * d_model, multiple of 64)
    max_seq: int = 1024         # RoPE table size; pretrain at 512, extend at the end
    rope_base: float = 10000.0
    qk_norm: bool = True        # stabilises fp16 training on T4
    tie_embeddings: bool = True

    def to_dict(self):
        return asdict(self)


# Tiny config used only for smoke tests on CPU.
TINY = ModelConfig(vocab_size=512, n_layer=2, d_model=64, n_head=4, n_kv_head=2,
                   ffn_dim=128, max_seq=128)

# Special tokens (ids are assigned first in the tokenizer).
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>"]
