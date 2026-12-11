import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 50257
    context: int = 1024
    width: int = 768
    heads: int = 12
    layers: int = 12


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("width must be divisible by heads")
        self.heads = cfg.heads
        self.softmax = nn.Softmax(dim=-1)
        self.c_attn = nn.Linear(cfg.width, 3 * cfg.width)
        self.c_proj = nn.Linear(cfg.width, cfg.width)

    def forward(self, x):
        batch, length, width = x.shape
        head_width = width // self.heads
        q, k, v = (
            part.reshape(batch, length, self.heads, head_width).transpose(1, 2)
            for part in self.c_attn(x).chunk(3, dim=-1)
        )
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(head_width)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        weights = self.softmax(scores.masked_fill(future, float("-inf")))
        mix = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        return self.c_proj(mix)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_proj = nn.Linear(4 * width, width)

    def forward(self, x):
        h = self.c_fc(x)
        gate = torch.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h.pow(3)))
        return self.c_proj(0.5 * h * (1 + gate))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.width)
        self.mlp = MLP(cfg.width)

    def forward(self, x):
        mid = x + self.attn(self.ln_1(x))
        return mid + self.mlp(self.ln_2(mid))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab, cfg.width)
        self.wpe = nn.Embedding(cfg.context, cfg.width)
        self.h = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.width)

    def forward(self, ids):
        length = ids.size(1)
        if not 0 < length <= self.cfg.context:
            raise ValueError("sequence length outside context window")
        positions = torch.arange(length, device=ids.device)
        x = self.wte(ids) + self.wpe(positions)
        for block in self.h:
            x = block(x)
        return F.linear(self.ln_f(x), self.wte.weight)

    @torch.no_grad()
    def load_reference(self, reference):
        source = reference.transformer.state_dict()
        for name, param in self.named_parameters():
            weight = source[name]
            if name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                weight = weight.T
            if weight.shape != param.shape:
                raise ValueError(f"{name}: {weight.shape} != {param.shape}")
            param.copy_(weight)

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.0, generator=None):
        if temperature < 0 or count < 0:
            raise ValueError("count and temperature must be nonnegative")
        for _ in range(count):
            logits = self(ids[:, -self.cfg.context :])[:, -1]
            if temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = (logits / temperature).softmax(dim=-1)
                token = torch.multinomial(probs, 1, generator=generator)
            ids = torch.cat((ids, token), dim=1)
        return ids
