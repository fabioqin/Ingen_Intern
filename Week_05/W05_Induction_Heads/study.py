"""GPT-2 small, two adjacent blocks of random token IDs, no start token."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from Week_03.W03_MinGPT.compare import REFERENCE, REVISION
from Week_03.W03_MinGPT.model import GPT, Config

OUT = Path(__file__).resolve().parents[1] / "evidence"
TRIO = [(5, 5), (6, 9), (7, 10)]
CONTROLS = [(5, 7), (6, 3), (7, 4)]


def pairs(n, d, seed, vocab=50257):
    rng = torch.Generator().manual_seed(seed)
    a, b = torch.randint(vocab, (2, n, d), generator=rng)
    return torch.cat([a, a], 1), torch.cat([b, a], 1)


def induction(p):
    """Query D+j attends to key j+1. The last query has no observed target."""
    d = p.size(-1) // 2
    return p[..., d:-1, 1:d].diagonal(dim1=-2, dim2=-1).mean(-1)


def losses(logits, targets):
    ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
    return ce.view_as(targets).mean(1)


def forward(model, ids, replace=None, donor=None, collect=False):
    """Replace (layer, head) outputs before projection or patch L5H5 K/Q."""
    d = ids.size(1) // 2
    n = model.cfg.heads
    scores, previous, outputs = [], [], []

    def observe(module, inputs, p):
        scores.append(induction(p))
        previous.append(p.diagonal(-1, -2, -1).mean(-1))

    def edit(layer):
        def hook(module, inputs):
            z = inputs[0].unflatten(-1, (n, -1))
            if collect:
                outputs.append(z)
            if replace:
                z = z.clone()
                for (i, h), value in replace.items():
                    if i == layer:
                        z[:, :, h] = value
                return (z.flatten(-2),)

        return hook

    def transfer(module, inputs, qkv):
        part, values = donor
        out = qkv.clone().unflatten(-1, (3, n, -1))
        out[:, :, part, 5] = values
        return out.flatten(-3)

    x = model.wte(ids) + model.wpe(torch.arange(2 * d))
    with ExitStack() as hooks:
        for i, block in enumerate(model.h):
            attn = block.attn
            hooks.enter_context(attn.softmax.register_forward_hook(observe))
            hooks.enter_context(attn.c_proj.register_forward_pre_hook(edit(i)))
            if i == 5 and donor is not None:
                hooks.enter_context(attn.c_attn.register_forward_hook(transfer))
            x = block(x)
    logits = F.linear(model.ln_f(x[:, d:-1]), model.wte.weight)
    target = ids[:, d + 1 :]
    return (
        losses(logits, target),
        (logits.argmax(-1) == target).sum(1),
        torch.stack(scores, 1),
        torch.stack(previous, 1),
        outputs,
    )


def donor_slice(model, ids, source, means, part):
    """Transfer only one projection from a pass with the source mean-ablated."""

    def capture(module, inputs, qkv):
        saved.append(qkv.unflatten(-1, (3, model.cfg.heads, -1))[:, :, part, 5].clone())

    saved = []
    with model.h[5].attn.c_attn.register_forward_hook(capture):
        forward(model, ids, {source: means[source]})
    return part, saved[0]


def calibration(model, ids):
    totals = []
    for batch in ids.split(4):
        outputs = forward(model, batch, collect=True)[-1]
        totals.append(torch.stack([z.sum(0) for z in outputs]))
    avg = torch.stack(totals).sum(0) / len(ids)
    return {
        (i, h): layer[:, h]
        for i, layer in enumerate(avg)
        for h in range(model.cfg.heads)
    }


def projections(model, ids, outputs):
    """Raw and vocabulary-centered target projections, without shared bias or LN."""
    target = model.wte(ids[:, ids.size(1) // 2 + 1 :])
    center = model.wte.weight.mean(0)
    values = []
    for block, z in zip(model.h, outputs):
        w = block.attn.c_proj.weight
        mix = z[:, ids.size(1) // 2 : -1]
        raw = F.linear(target, w.T).reshape_as(mix)
        offset = F.linear(center, w.T).reshape(mix.shape[-2:])
        values.append(
            torch.stack([(mix * r).sum(-1).mean((0, 1)) for r in (raw, raw - offset)])
        )
    return torch.stack(values, 1)


@torch.inference_mode()
def measure(model, ids, means, heads=(), zero=False, patch=None, scan=False):
    replace = {h: 0 if zero else means[h] for h in heads}
    rows, copy = [], []
    for x in ids.split(4):
        donor = donor_slice(model, x, patch[0], means, patch[1]) if patch else None
        ce, hits, scores, prev, out = forward(model, x, replace, donor, scan)
        rows.append((ce, hits, scores, prev))
        if scan:
            copy.append(projections(model, x, out))
    ce, hits, scores, prev = [torch.cat(parts) for parts in zip(*rows)]
    projection = torch.stack(copy).mean(0) if scan else None
    return ce.numpy(), hits.sum().item(), scores.mean(0), prev.mean(0), projection


def select(scores):
    """Match the top five by layer, selecting low scores within each layer."""
    ranking = sorted(np.ndindex(scores.shape), key=lambda h: scores[h].item())
    top = ranking[-5:][::-1]
    low = []
    for layer, _ in top:
        low.append(next(h for h in ranking if h[0] == layer and h not in top + low))
    return top, low


def groups(d, kind):
    if kind == "independent":
        return {"trio": TRIO} if d == 100 else {}
    tests = {f"L{i}H{j}": [(i, j)] for i, j in TRIO}
    tests.update(trio=TRIO, controls=CONTROLS, zero_L5H5=[(5, 5)])
    if d == 100:
        tests["L4H11"] = [(4, 11)]
    return tests


@torch.inference_mode()
def main():
    from transformers import GPT2LMHeadModel

    torch.set_num_threads(2)
    model = GPT(Config()).eval()
    model.load_reference(
        GPT2LMHeadModel.from_pretrained(
            REFERENCE, revision=REVISION, use_safetensors=True
        )
    )
    OUT.mkdir(exist_ok=True)
    heads, effects = [], []
    for d in (8, 25, 100):
        for kind, ids, fit in zip(
            ("repeat", "independent"), pairs(64, d, 5000 + d), pairs(32, d, 6000 + d)
        ):
            tests = groups(d, kind)
            means = calibration(model, fit) if tests else {}
            clean = measure(model, ids, means, scan=d == 100 and kind == "repeat")
            _, _, scores, previous, copy = clean
            frame = pd.DataFrame(
                list(np.ndindex(scores.shape)), columns=["layer", "head"]
            )
            frame["d"], frame["kind"] = d, kind
            frame["induction"] = scores.flatten().numpy()
            frame["previous"] = previous.flatten().numpy()
            if copy is not None:
                frame[["raw", "centered"]] = copy.flatten(1).T.numpy()
                top, low = select(scores)
                print("Top and control heads", top, low, flush=True)
            heads.append(frame)
            compare(model, ids, kind, means, tests, clean, effects)
    ids = pairs(64, 100, 7100)[0]
    means = calibration(model, pairs(32, 100, 8100)[0])
    tests = {
        "top5": top,
        "low5": low,
        "trio": TRIO,
        **{f"L{i}H{j}": [(i, j)] for i, j in top},
    }
    compare(model, ids, "holdout", means, tests, measure(model, ids, means), effects)
    pd.concat(heads).to_csv(OUT / "heads.csv", index=False, float_format="%.7f")
    pd.DataFrame(effects).to_csv(OUT / "effects.csv", index=False, float_format="%.7f")


def compare(model, ids, kind, means, tests, clean, effects):
    d = ids.size(1) // 2
    idx = np.random.default_rng(905).integers(len(ids), size=(10000, len(ids)))

    def record(name, result):
        ce, hits, scores, _, _ = result
        diff = ce.astype(float) - clean[0]
        lo, hi = np.quantile(diff[idx].mean(1), [0.025, 0.975])
        effects.append(
            dict(
                d=d,
                kind=kind,
                condition=name,
                loss=ce.mean(),
                delta=diff.mean(),
                low=lo,
                high=hi,
                hits=hits,
                targets=len(ids) * (d - 1),
                increased=int((diff > 0).sum()),
                L5H5=scores[5, 5].item(),
            )
        )
        print(d, kind, name, float(ce.mean()), hits, flush=True)

    record("clean", clean)
    for name, heads in tests.items():
        record(name, measure(model, ids, means, heads, zero=name.startswith("zero")))
    if kind == "repeat" and d == 100:
        for src, part in [((4, 11), 1), ((4, 11), 0), ((4, 10), 1)]:
            name = f"{'QK'[part]}_L4H{src[1]}"
            record(name, measure(model, ids, means, patch=(src, part)))


if __name__ == "__main__":
    main()
