import numpy as np
import pandas as pd

from Week_06.W06_Patching_Toolkit.study import (
    FRESH_NAMES,
    FRESH_TEMPLATES,
    OUT,
    prompts,
)
from Week_06.W06_Patching_Toolkit.summarize import KEY, aggregate


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def test_recorded_prompts_and_site_coverage():
    rows = read("prompts")
    for context in ("plain", "other", "duplicate"):
        expected = prompts(context)
        actual = rows[rows.context == context]
        pd.testing.assert_frame_equal(
            actual[expected.columns].reset_index(drop=True), expected
        )
    fresh = read("validation")
    expected = prompts("plain", FRESH_NAMES, FRESH_TEMPLATES)
    pd.testing.assert_frame_equal(fresh[expected.columns], expected)
    assert set(rows.io).isdisjoint(fresh.io)
    trials = read("trials")
    assert len(trials) == (288 + 48 + 60) * 64
    assert not trials.duplicated(KEY + ["example"]).any()
    assert trials.groupby(KEY).example.nunique().eq(64).all()
    assert np.isfinite(trials[["exact", "estimate"]]).all().all()
    last = trials.query("kind == 'resid' and layer == 11 and pos == 13")
    base = rows[rows.context == "plain"]
    np.testing.assert_allclose(
        last.sort_values("example").exact,
        base.clean_margin - base.corrupt_margin,
        atol=2e-5,
    )


def test_summaries_and_interpolation():
    sites, effects = aggregate(read("prompts"), read("trials"), read("validation"))
    pd.testing.assert_frame_equal(sites, read("sites"), atol=1e-6)
    pd.testing.assert_frame_equal(effects, read("effects"), atol=1e-6)
    curve = read("curve")
    assert len(curve) == 16
    for kind, rows in curve.groupby("kind"):
        block = sites[sites.kind == kind]
        worst = block.loc[block.error.abs().idxmax()]
        assert (rows[KEY] == worst[KEY]).all().all()
        np.testing.assert_allclose(
            rows.estimate, rows.alpha * worst.estimate, atol=2e-5
        )
        np.testing.assert_allclose(
            rows.exact.iloc[[0, -1]], [0, worst.exact], atol=2e-5
        )


def test_direct_paths_use_the_same_swap():
    from Week_06.W06_Patching_Toolkit.paths import abc_prompts

    paths = read("paths")
    abc = list(abc_prompts(prompts("plain")))
    assert paths.groupby(["layer", "head"]).size().tolist() == [64] * 5
    assert paths.abc.tolist() == abc * 5
    for text in abc:
        assert len({text.split()[i] for i in (1, 3, 9)}) == 3
    trials = read("trials").query("kind == 'head' and pos == 13")
    paired = paths.merge(trials, on=["example", "layer", "head"], validate="one_to_one")
    assert len(paired) == len(paths)
    np.testing.assert_allclose(paired.swap_total, paired.exact, atol=2e-5)
    last = paths.query("layer == 11")
    np.testing.assert_allclose(last.swap_total, last.swap_direct, atol=2e-5)
