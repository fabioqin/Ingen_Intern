"""Clean-to-corrupt activation patching for the Week 3 GPT model."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Site:
    kind: str  # head before projection, attention output, MLP output or block output
    layer: int
    pos: int
    head: int | None = None

    def index(self, cfg):
        if self.kind not in {"head", "attn", "mlp", "resid"}:
            raise ValueError("unknown component")
        if not 0 <= self.layer < cfg.layers:
            raise ValueError("layer out of range")
        if self.kind == "head":
            if self.head is None or not 0 <= self.head < cfg.heads:
                raise ValueError("invalid head")
            width = cfg.width // cfg.heads
            channels = slice(self.head * width, (self.head + 1) * width)
        elif self.head is not None:
            raise ValueError("only a head has a head index")
        else:
            channels = slice(None)
        return slice(None), self.pos, channels


def margin(model, x, answers):
    """Compute only the two relevant logits at END, with fixed clean labels."""
    directions = model.wte(answers[:, 0]) - model.wte(answers[:, 1])
    return (model.ln_f(x[:, -1]) * directions).sum(-1)


def _hook(stack, block, kind, transform):
    # c_proj takes the concatenation of heads. Returning None leaves it untouched.
    if kind == "head":

        def before(module, args):
            new = transform(args[0])
            return None if new is None else (new,)

        handle = block.attn.c_proj.register_forward_pre_hook(before)
    else:
        module = block if kind == "resid" else getattr(block, kind)
        handle = module.register_forward_hook(lambda m, args, out: transform(out))
    stack.enter_context(handle)


def _trace(model, ids, answers, gradients):
    cache = {}
    with torch.set_grad_enabled(gradients), ExitStack() as stack:
        x = model.wte(ids) + model.wpe(torch.arange(ids.size(1), device=ids.device))
        x = x.detach().requires_grad_(gradients)
        cache["resid", -1] = x
        for i, block in enumerate(model.h):
            for kind in ("head", "attn", "mlp", "resid"):

                def save(value, key=(kind, i)):
                    cache[key] = value

                _hook(stack, block, kind, save)
            x = block(x)
        score = margin(model, x, answers)
        grads = {}
        if gradients:
            # Summing leaves one unscaled gradient per example in this batch.
            grads = dict(
                zip(cache, torch.autograd.grad(score.sum(), tuple(cache.values())))
            )
        return score.detach(), {k: v.detach() for k, v in cache.items()}, grads


class Patcher:
    """Cache the donor and recipient once and replay from the first edit."""

    def __init__(self, model, clean, corrupt, answers):
        if model.training:
            raise ValueError("call model.eval() before patching")
        if (
            clean.ndim != 2
            or clean.shape != corrupt.shape
            or answers.shape != (len(clean), 2)
        ):
            raise ValueError("expected aligned prompts and two answers per example")
        self.model = model
        self.answers = answers
        self.clean, self.donor, _ = _trace(model, clean, answers, False)
        self.corrupt, self.base, self.grad = _trace(model, corrupt, answers, True)

    def attribution(self, site):
        """First derivative of the signed logit difference along the patch."""
        key = site.kind, site.layer
        idx = site.index(self.model.cfg)
        change = self.donor[key][idx] - self.base[key][idx]
        return (self.grad[key][idx] * change).sum(-1)

    @torch.no_grad()
    def patch(self, *sites, alpha=1.0, freeze_later=False):
        """Per-example change from corrupt. For groups, insert each clean output."""
        if freeze_later and (len(sites) != 1 or sites[0].kind != "head"):
            raise ValueError("the direct path test takes a single head")
        if not sites:
            return torch.zeros_like(self.corrupt)
        edits = {}
        for site in sites:
            idx = site.index(self.model.cfg)
            edits.setdefault((site.kind, site.layer), []).append(idx)
        start = min(s.layer for s in sites)
        x = self.base["resid", start - 1]
        with ExitStack() as stack:
            for (kind, layer), indices in edits.items():

                def replace(value, source=self.donor[kind, layer], indices=indices):
                    out = value.clone()
                    for idx in indices:
                        out[idx] = torch.lerp(value[idx], source[idx], alpha)
                    return out

                _hook(stack, self.model.h[layer], kind, replace)
            for i in range(start, len(self.model.h)):
                if freeze_later and i > start:
                    # Preserve residual and MLP paths only, as in Wang et al., App. B.
                    _hook(
                        stack,
                        self.model.h[i],
                        "attn",
                        lambda _, k=i: self.base["attn", k],
                    )
                x = self.model.h[i](x)
        return margin(self.model, x, self.answers) - self.corrupt
