"""A small GPT in plain PyTorch, modernized for a hard 2,000-step /
2,000,000-param CPU budget:

  - tied input/output embeddings (frees the "vocab tax" into depth/width)
  - RoPE instead of learned absolute positions (zero extra params, and
    lets evaluate.py use a longer context window than training used)
  - pre-RMSNorm instead of pre-LayerNorm (fewer params, stable grads)
  - SwiGLU-style gated MLP (or ReLU^2, see Config.mlp_kind)
  - QK-norm (RMSNorm on q/k after RoPE) for logit stability at high LR
  - zero-init on the residual-writing projections (attn.proj, mlp.down)
    plus a 1/sqrt(2*n_layer) scale on their weights, so the model starts
    close to the identity function and early steps aren't wasted
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 256      # overwritten from the tokenizer at train time
    block_size = 256
    n_layer = 4
    n_head = 4
    n_embd = 160
    dropout = 0.0
    tie_weights = True
    mlp_kind = "swiglu"    # "swiglu" or "relu2"
    rope_theta = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def _rope_cache(seq_len, head_dim, theta, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device,
                                              dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                     # (T, hd/2)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)  # (T, hd)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos.to(dtype), sin.to(dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x, cos, sin):
    # x: (B, n_head, T, hd); cos/sin: (T, hd)
    return x * cos[None, None, :, :] + _rotate_half(x) * sin[None, None, :, :]


class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope_theta = cfg.rope_theta
        self._rope_cache = None
        self._rope_len = 0

    def _get_rope(self, T, device, dtype):
        if self._rope_cache is None or self._rope_len < T or \
                self._rope_cache[0].device != device:
            cos, sin = _rope_cache(T, self.head_dim, self.rope_theta,
                                    device, dtype)
            self._rope_cache = (cos, sin)
            self._rope_len = T
        cos, sin = self._rope_cache
        return cos[:T], sin[:T]

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = self._get_rope(T, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.mlp_kind
        if cfg.mlp_kind == "swiglu":
            hidden = int(8 * cfg.n_embd / 3)
            hidden = ((hidden + 7) // 8) * 8   # round to multiple of 8
            self.gate = nn.Linear(cfg.n_embd, hidden, bias=False)
            self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
            self.down = nn.Linear(hidden, cfg.n_embd, bias=False)
        else:  # relu2
            hidden = 4 * cfg.n_embd
            self.up = nn.Linear(cfg.n_embd, hidden, bias=False)
            self.down = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            h = F.silu(self.gate(x)) * self.up(x)
        else:
            h = F.relu(self.up(x)).square()
        return self.drop(self.down(h))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        # zero-init residual-writing projections + scale by depth
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.proj.weight)
            nn.init.zeros_(blk.mlp.down.weight)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
