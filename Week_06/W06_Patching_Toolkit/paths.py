"""Follow up the five END heads in Wang et al., Fig. 3 and Appendix B."""

import numpy as np
import pandas as pd
import torch

from Week_03.W03_MinGPT.compare import REFERENCE, REVISION
from Week_03.W03_MinGPT.model import GPT, Config

from .patching import Patcher, Site
from .study import GROUPS, NAMES, OUT, TEMPLATES, encode, prompts


def abc_prompts(frame):
    rng = np.random.default_rng(607)
    for row in frame.itertuples():
        options = [n for n in NAMES if n not in (row.io, row.subject)]
        names = rng.choice(options, 3, replace=False)
        yield TEMPLATES[row.template].format(*names)


def main():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(3)
    model = GPT(Config()).eval().requires_grad_(False)
    model.load_reference(
        GPT2LMHeadModel.from_pretrained(
            REFERENCE, revision=REVISION, use_safetensors=True
        )
    )
    tokenizer = GPT2TokenizerFast.from_pretrained(REFERENCE, revision=REVISION)
    frame = prompts("plain")
    clean, corrupt, answers, _ = encode(frame, tokenizer)
    abc = list(abc_prompts(frame))
    unrelated = tokenizer(abc, add_special_tokens=False, return_tensors="pt").input_ids
    if not torch.equal(
        (unrelated != clean).nonzero()[:, 1].view(len(frame), -1),
        torch.tensor([1, 3, 9]).expand(len(frame), 3),
    ):
        raise ValueError("ABC must replace exactly the three name tokens")
    restore = Patcher(model, clean, corrupt, answers)
    disrupt = Patcher(model, unrelated, clean, answers)
    rows = []
    for layer, head in GROUPS["movers"] + GROUPS["negative"]:
        site = Site("head", layer, -1, head)
        # A positive ABC value is a drop from the original clean margin.
        rows.append(
            pd.DataFrame(
                dict(
                    example=frame.example,
                    abc=abc,
                    layer=layer,
                    head=head,
                    swap_total=restore.patch(site).numpy(),
                    swap_direct=restore.patch(site, freeze_later=True).numpy(),
                    abc_drop=-disrupt.patch(site, freeze_later=True).numpy(),
                )
            )
        )
    result = pd.concat(rows)
    print(
        result.groupby(["layer", "head"])[
            ["swap_total", "swap_direct", "abc_drop"]
        ].mean()
    )
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT / "paths.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
