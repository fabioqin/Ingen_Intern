import pytest
import torch

from Week_03.W03_MinGPT.model import GPT, Config
from Week_06.W06_Patching_Toolkit.patching import Patcher, Site
from Week_06.W06_Patching_Toolkit.study import prompts


@pytest.fixture
def sample():
    torch.manual_seed(6)
    cfg = Config(width=12, layers=3, heads=3, vocab=19, context=10)
    model = GPT(cfg).double().eval()
    clean = torch.tensor([[2, 3, 5, 3, 7, 9], [4, 6, 5, 4, 7, 9]])
    answers = torch.tensor([[2, 3], [6, 4]])
    corrupt = clean.clone()
    corrupt[:, 3] = answers[:, 0]
    return Patcher(model, clean, corrupt, answers), clean, corrupt


def read_logits(run, ids):
    logits = run.model(ids)[:, -1].gather(1, run.answers)
    return logits[:, 0] - logits[:, 1]


def test_prompts_change_only_the_giver():
    base = prompts("plain")
    assert len(set(base.clean) | set(base.corrupt)) == 128
    assert base.io.value_counts().eq(2).all()
    for context in ("plain", "other", "duplicate"):
        frame = prompts(context)
        assert frame.groupby(["pair", "template"]).order.nunique().eq(2).all()
        for row in frame.itertuples():
            changed = [
                (a, b)
                for a, b in zip(row.clean.split(), row.corrupt.split(), strict=True)
                if a != b
            ]
            assert changed == [(row.subject, row.io)]


def test_scores_and_controls(sample):
    p, clean, corrupt = sample
    torch.testing.assert_close(read_logits(p, clean), p.clean)
    torch.testing.assert_close(read_logits(p, corrupt), p.corrupt)
    torch.testing.assert_close(p.patch(Site("resid", 2, -1)), p.clean - p.corrupt)
    for site in (Site("resid", 0, 2), Site("head", 1, 2, 0), Site("mlp", 2, 3)):
        torch.testing.assert_close(p.patch(site), torch.zeros_like(p.clean))
    assert all(param.grad is None for param in p.model.parameters())


def test_patch_matches_full_forward_and_removes_hooks(sample):
    p, _, corrupt = sample

    # Independently replace head 1 (channels 4..7), from a full model forward.
    def swap(module, args):
        x = args[0].clone()
        x[:, -1, 4:8] = p.donor["head", 1][:, -1, 4:8]
        return (x,)

    with p.model.h[1].attn.c_proj.register_forward_pre_hook(swap):
        expected = read_logits(p, corrupt) - p.corrupt
    assert expected.abs().max() > 1e-6
    torch.testing.assert_close(p.patch(Site("head", 1, -1, 1)), expected)
    heads = [Site("head", 1, -1, h) for h in range(3)]
    torch.testing.assert_close(p.patch(*heads), p.patch(Site("attn", 1, -1)))
    with pytest.raises(IndexError):
        p.patch(Site("head", 1, 100, 1))
    torch.testing.assert_close(read_logits(p, corrupt), p.corrupt)


@pytest.mark.parametrize(
    "site",
    [
        Site("head", 0, 3, 2),
        Site("attn", 1, -1),
        Site("mlp", 1, -1),
        Site("resid", 0, 3),
    ],
)
def test_attribution_is_the_local_derivative(sample, site):
    p, _, _ = sample
    eps = 1e-5
    slope = (p.patch(site, alpha=eps) - p.patch(site, alpha=-eps)) / (2 * eps)
    assert slope.abs().max() > 1e-7
    torch.testing.assert_close(slope, p.attribution(site), rtol=1e-5, atol=1e-8)


def test_direct_path_blocks_other_attention_heads(sample):
    p, _, _ = sample
    # At an earlier position the edit needs later attention to reach END.
    early = Site("head", 0, 3, 2)
    assert p.patch(early).abs().max() > 1e-7
    torch.testing.assert_close(
        p.patch(early, freeze_later=True), torch.zeros_like(p.clean)
    )
    # In the final layer there is no attention left to freeze.
    late = Site("head", 2, -1, 0)
    torch.testing.assert_close(p.patch(late, freeze_later=True), p.patch(late))
