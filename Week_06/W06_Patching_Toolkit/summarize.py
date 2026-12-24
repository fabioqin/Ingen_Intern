"""Calculate paired effects and percentile intervals from saved model outputs."""

import numpy as np
import pandas as pd

from .study import GROUPS, OUT

SEED = 606
KEY = ["kind", "layer", "head", "pos"]


def summarize(frame, columns):
    gap = frame.clean_margin - frame.corrupt_margin
    values = frame[columns].assign(gap=gap).groupby(frame.pair).mean()
    # Every pair contributes both templates in both orders. Resample whole pairs.
    rng = np.random.default_rng(SEED)
    indices = rng.integers(len(values), size=(10000, len(values)))
    boot = values.to_numpy()[indices].mean(axis=1)
    rows = []
    for i, name in enumerate(columns):
        lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
        rows.append(
            dict(
                test=name,
                delta=frame[name].mean(),
                low=lo,
                high=hi,
                recovery=frame[name].mean() / gap.mean(),
            )
        )
    return pd.DataFrame(rows)


def aggregate(prompts, trials, validation):
    primary = prompts[prompts.context == "plain"]
    gap = (primary.clean_margin - primary.corrupt_margin).mean()
    sites = trials.groupby(KEY)[["exact", "estimate"]].mean().reset_index()
    sites["recovery"] = sites.exact / gap
    sites["error"] = sites.estimate - sites.exact
    effects = []
    for context, frame in prompts.groupby("context", sort=False):
        frame = frame.assign(contrast=frame.movers - frame.controls)
        effects.append(summarize(frame, [*GROUPS, "contrast"]).assign(context=context))
    checks = []
    for family in ("head", "resid"):
        block = sites[sites.kind == family]
        worst = block.loc[block.error.abs().idxmax()]
        checks.append(family + "_exact")
        checks.append(family + "_estimate")
        validation = validation.assign(
            **{
                family
                + "_error": validation[family + "_estimate"]
                - validation[family + "_exact"]
            }
        )
        checks.append(family + "_error")
        print(family, "largest absolute mean error", worst.to_dict())
    effects.append(summarize(validation, checks).assign(context="validation"))
    return sites, pd.concat(effects, ignore_index=True)


def main():
    sites, effects = aggregate(
        *(
            pd.read_csv(OUT / (name + ".csv"))
            for name in ("prompts", "trials", "validation")
        )
    )
    sites.to_csv(OUT / "sites.csv", index=False, float_format="%.8f")
    effects.to_csv(OUT / "effects.csv", index=False, float_format="%.8f")
    print(effects.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
