"""MiniGPT decoder-only Transformer with RMSNorm, RoPE, and SwiGLU.

This is an architecture implementation. It does not imply that the model has been
trained. The 2.4B configuration requires sharded training infrastructure.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q, k):
        seq_len = q.shape[-2]
        positions = torch.arange(seq_len, device=q.device, dtype=torch.float32)
        inv_freq = self.inv_freq.to(device=q.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=q.dtype)[None, None, :, :]
        sin = emb.sin().to(dtype=q.dtype)[None, None, :, :]
        return (
            q * cos + rotate_half(q) * sin,
            k * cos + rotate_half(k) * sin,
        )


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg.get("num_key_value_heads", self.num_heads)
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.head_dim = width // self.num_heads
        if self.head_dim * self.num_heads != width:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.kv_groups = self.num_heads // self.num_kv_heads
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        self.qkv = nn.Linear(width, q_width + 2 * kv_width, bias=False)
        self.out = nn.Linear(q_width, width, bias=False)
        self.rope = RotaryEmbedding(
            self.head_dim, cfg.get("rope_theta", 10000.0)
        )
        self.dropout = float(cfg.get("attention_dropout", 0.0))

    def forward(self, x):
        batch, seq_len, width = x.shape
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        q, k, v = self.qkv(x).split((q_width, kv_width, kv_width), dim=-1)

        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)

        if self.kv_groups > 1:
            k = k.repeat_interleave(self.kv_groups, dim=1)
            v = v.repeat_interleave(self.kv_groups, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, width)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate = nn.Linear(width, intermediate, bias=False)
        self.up = nn.Linear(width, intermediate, bias=False)
        self.down = nn.Linear(intermediate, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self.attn_norm = RMSNorm(width, cfg.get("rms_norm_eps", 1e-6))
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(width, cfg.get("rms_norm_eps", 1e-6))
        self.ffn = SwiGLU(width, cfg["intermediate_size"])

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MiniGPTForCausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = cfg["vocab_size"]
        self.max_seq_len = cfg.get("max_sequence_length", cfg.get("context_length"))
        if not self.max_seq_len:
            raise ValueError("Config must define max_sequence_length or context_length")

        width = cfg["hidden_size"]
        self.token_embeddings = nn.Embedding(self.vocab_size, width)
        self.layers = nn.ModuleList(
            TransformerBlock(cfg) for _ in range(cfg["num_layers"])
        )
        self.final_norm = RMSNorm(width, cfg.get("rms_norm_eps", 1e-6))
        self.lm_head = nn.Linear(width, self.vocab_size, bias=False)
        if cfg.get("tie_word_embeddings", False):
            self.lm_head.weight = self.token_embeddings.weight
        self.activation_checkpointing = bool(cfg.get("activation_checkpointing", False))

    def forward(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError("Input exceeds configured maximum sequence length")

        x = self.token_embeddings(input_ids)
        for layer in self.layers:
            if self.activation_checkpointing and self.training and x.requires_grad:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.lm_head(self.final_norm(x))


def count_parameters(cfg):
    """Exact count for this implementation, including embeddings and untied head."""
    width = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads", heads)
    layers = cfg["num_layers"]
    vocab = cfg["vocab_size"]
    intermediate = cfg["intermediate_size"]

    if width % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    head_dim = width // heads
    attention_per_layer = (
        heads * head_dim * width
        + 2 * kv_heads * head_dim * width
        + width * (heads * head_dim)
    )
    swiglu_per_layer = 3 * width * intermediate
    norms = layers * 2 * width + width
    embeddings = vocab * width
    output = 0 if cfg.get("tie_word_embeddings", False) else vocab * width
    return (
        layers * (attention_per_layer + swiglu_per_layer)
        + norms + embeddings + output
    )
