"""MiniGPT decoder-only Transformer with RMSNorm, RoPE, and SwiGLU.

The parameter-count helper mirrors the modules instantiated below. The 2.4B
configuration is a rounded model-size target; its exact count is stored in JSON.
"""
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
        if cfg.get("attention_bias", False):
            raise ValueError("This implementation currently supports attention_bias=false only")
        self.head_dim = width // self.num_heads
        if self.head_dim * self.num_heads != width:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.kv_groups = self.num_heads // self.num_kv_heads
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        self.qkv = nn.Linear(width, q_width + 2 * kv_width, bias=False)
        self.out = nn.Linear(q_width, width, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, cfg.get("rope_theta", 10000.0))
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


def parameter_breakdown(cfg):
    """Exact trainable-parameter count for the modules in MiniGPTForCausalLM."""
    width = int(cfg["hidden_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", heads))
    layers = int(cfg["num_layers"])
    vocab = int(cfg["vocab_size"])
    intermediate = int(cfg["intermediate_size"])

    if width <= 0 or heads <= 0 or kv_heads <= 0 or layers <= 0:
        raise ValueError("Model dimensions must be positive")
    if intermediate <= 0 or vocab <= 0:
        raise ValueError("Vocabulary and intermediate dimensions must be positive")
    if width % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if cfg.get("attention_bias", False):
        raise ValueError("This implementation currently supports attention_bias=false only")

    head_dim = width // heads
    if head_dim % 2:
        raise ValueError("RoPE requires an even attention head dimension")

    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    attention_per_layer = width * (q_width + 2 * kv_width) + q_width * width
    swiglu_per_layer = width * intermediate * 2 + intermediate * width
    normalization = layers * 2 * width + width
    token_embeddings = vocab * width
    lm_head = 0 if cfg.get("tie_word_embeddings", False) else vocab * width

    return {
        "attention": layers * attention_per_layer,
        "swiglu": layers * swiglu_per_layer,
        "normalization": normalization,
        "token_embeddings": token_embeddings,
        "lm_head": lm_head,
    }


def count_parameters(cfg):
    """Return the exact number of unique trainable parameters for this implementation."""
    return sum(parameter_breakdown(cfg).values())
