"""CPU replication of selected IOI head effects, with a one-token role swap."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Week_03.W03_MinGPT.compare import REFERENCE, REVISION
from Week_03.W03_MinGPT.model import GPT, Config

from .patching import Patcher, Site

OUT = Path(__file__).resolve().parents[1] / "evidence"
NAMES = """John Mary Jane Paul David Lisa Alice Bob Peter James Sarah Alex Tom Emma
Anna Daniel Michael Kate Robert Amy Sam Lucy Mark Laura George Rachel Adam Grace
Nick Eric Andrew Sue""".split()
TEMPLATES = (
    "When {} and {} went to the store, {} gave a book to",
    "After {} and {} walked to the park, {} handed a ball to",
)
FRESH_NAMES = """Ben Rose Steven Linda Henry Susan Frank Julia Brian Helen Kevin
Rebecca Andy Nancy Edward Victoria""".split()
FRESH_TEMPLATES = (
    "While {} and {} waited at the station, {} gave a ticket to",
    "As {} and {} sat in the kitchen, {} passed a cup to",
)
GROUPS = {
    "movers": [(9, 6), (9, 9), (10, 0)],
    "controls": [(9, 1), (9, 2), (10, 3)],
    "negative": [(10, 7), (11, 10)],
    "inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
}


def prompts(context, names=NAMES, templates=TEMPLATES):
    """Each name pair occurs in both orders. Reverse roles between templates."""
    rows = []
    for pair, (a, b) in enumerate(zip(names[::2], names[1::2], strict=True)):
        for t, template in enumerate(templates):
            io, subject = (a, b) if t == 0 else (b, a)
            prefix = {
                "plain": "",
                "other": "Yesterday Jack smiled. ",
                "duplicate": f"Yesterday {io} smiled. ",
            }[context]
            for order, (x, y) in [("ABBA", (io, subject)), ("BABA", (subject, io))]:
                rows.append(
                    dict(
                        context=context,
                        example=len(rows),
                        pair=pair,
                        template=t,
                        order=order,
                        io=io,
                        subject=subject,
                        clean=prefix + template.format(x, y, subject),
                        corrupt=prefix + template.format(x, y, io),
                    )
                )
    return pd.DataFrame(rows)


def encode(frame, tokenizer):
    def ids(column):
        return tokenizer(
            column.tolist(), add_special_tokens=False, return_tensors="pt"
        ).input_ids

    clean, corrupt = ids(frame.clean), ids(frame.corrupt)
    answers = torch.cat([ids(" " + frame.io), ids(" " + frame.subject)], dim=1)
    if answers.shape != (len(frame), 2):
        raise ValueError("need two single-token names")
    diff = (clean != corrupt).nonzero()
    if (
        not torch.equal(diff[:, 0], torch.arange(len(frame)))
        or diff[:, 1].unique().numel() != 1
    ):
        raise ValueError("expected one aligned change per row")
    s2 = int(diff[0, 1])
    if not (
        torch.equal(clean[:, s2], answers[:, 1])
        and torch.equal(corrupt[:, s2], answers[:, 0])
    ):
        raise ValueError("incorrect subject swap")
    return clean, corrupt, answers, s2


def scan(run, s2):
    """Exact and first-order interventions, in identical units, at identical sites."""
    rows = []
    for layer in range(run.model.cfg.layers):
        print("Scanning layer", layer, flush=True)
        for pos in range(s2, run.base["resid", layer].size(1)):
            sites = [Site("resid", layer, pos)]
            if pos == s2 or pos == run.base["resid", layer].size(1) - 1:
                sites += [Site(k, layer, pos) for k in ("attn", "mlp")]
                sites += [
                    Site("head", layer, pos, h) for h in range(run.model.cfg.heads)
                ]
            for site in sites:
                rows.append(
                    pd.DataFrame(
                        dict(
                            example=np.arange(len(run.clean)),
                            kind=site.kind,
                            layer=layer,
                            head=-1 if site.head is None else site.head,
                            pos=pos,
                            exact=run.patch(site).numpy(),
                            estimate=run.attribution(site).numpy(),
                        )
                    )
                )
    return pd.concat(rows, ignore_index=True)


def curve(run, trials):
    # Inspect the largest absolute mean error in each family, after the sweep.
    rows = []
    for kind in ("head", "resid"):
        data = trials[trials.kind == kind]
        means = data.groupby(["layer", "head", "pos"])[["exact", "estimate"]].mean()
        layer, head, pos = (means.exact - means.estimate).abs().idxmax()
        site = Site(kind, layer, pos, None if head < 0 else head)
        for a in (0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1):
            rows.append(
                dict(
                    kind=kind,
                    layer=layer,
                    head=head,
                    pos=pos,
                    alpha=a,
                    exact=run.patch(site, alpha=a).mean().item(),
                    estimate=a * run.attribution(site).mean().item(),
                )
            )
    return pd.DataFrame(rows)


def validate(model, tokenizer, selected):
    """Retest the two error maxima with disjoint name pairs and templates."""
    frame = prompts("plain", FRESH_NAMES, FRESH_TEMPLATES)
    clean, corrupt, answers, s2 = encode(frame, tokenizer)
    if (s2, clean.size(1)) != (9, 14):
        raise ValueError("follow-up positions must match the primary run")
    run = Patcher(model, clean, corrupt, answers)
    frame["clean_margin"] = run.clean.numpy()
    frame["corrupt_margin"] = run.corrupt.numpy()
    for r in selected[selected.alpha == 1].itertuples():
        site = Site(r.kind, r.layer, r.pos, None if r.head < 0 else r.head)
        frame[r.kind + "_exact"] = run.patch(site).numpy()
        frame[r.kind + "_estimate"] = run.attribution(site).numpy()
    frame.to_csv(OUT / "validation.csv", index=False, float_format="%.8f")


def main():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(3)
    cfg = Config()
    model = GPT(cfg).eval().requires_grad_(False)
    model.load_reference(
        GPT2LMHeadModel.from_pretrained(
            REFERENCE, revision=REVISION, use_safetensors=True
        )
    )
    tokenizer = GPT2TokenizerFast.from_pretrained(REFERENCE, revision=REVISION)
    OUT.mkdir(exist_ok=True)
    frames = []
    for context in ("plain", "other", "duplicate"):
        frame = prompts(context)
        clean, corrupt, answers, s2 = encode(frame, tokenizer)
        run = Patcher(model, clean, corrupt, answers)
        frame["s2"] = s2
        frame["end"] = clean.size(1) - 1
        frame["clean_margin"] = run.clean.numpy()
        frame["corrupt_margin"] = run.corrupt.numpy()
        for name, group in GROUPS.items():
            sites = [Site("head", i, -1, h) for i, h in group]
            frame[name] = run.patch(*sites).numpy()
        print(context, frame.iloc[:, -6:].mean(), flush=True)
        frames.append(frame)
        if context == "plain":
            primary = run
            changed = s2
    pd.concat(frames).to_csv(OUT / "prompts.csv", index=False, float_format="%.8f")
    trials = scan(primary, changed)
    trials.to_csv(OUT / "trials.csv", index=False, float_format="%.8f")
    selected = curve(primary, trials)
    selected.to_csv(OUT / "curve.csv", index=False, float_format="%.8f")
    validate(model, tokenizer, selected)


if __name__ == "__main__":
    main()
