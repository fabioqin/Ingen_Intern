import torch

from Week_03.W03_MinGPT.model import GPT, Config
from Week_05.W05_Induction_Heads.study import (
    calibration,
    donor_slice,
    forward,
    induction,
    losses,
    pairs,
)


def test_successor_offset():
    aa, ba = pairs(4, 3, 17, 31)
    assert torch.equal(aa[:, :3], aa[:, 3:])
    assert torch.equal(aa[:, 3:], ba[:, 3:])
    assert not torch.equal(aa[:, :3], ba[:, :3])
    p = torch.zeros(3, 6, 6)
    p[0, 3, 1] = p[0, 4, 2] = 1
    p[1, 3, 0] = p[1, 4, 1] = p[2, 5, 3] = 1
    torch.testing.assert_close(induction(p), torch.tensor([1.0, 0.0, 0.0]))


@torch.inference_mode()
def test_mean_ablation_and_key_transfer():
    torch.manual_seed(5)
    model = GPT(Config(width=24, heads=6, layers=6, context=12, vocab=31)).eval()
    ids, _ = pairs(5, 6, 17, 31)
    logits = model(ids)
    clean, _, _, _, z = forward(model, ids, collect=True)
    torch.testing.assert_close(clean, losses(logits[:, 6:-1], ids[:, 7:]))
    means = calibration(model, ids)
    key = (4, 2)
    torch.testing.assert_close(means[key], z[4][:, :, 2].mean(0))
    assert not torch.equal(clean, forward(model, ids, {key: means[key]})[0])
    donor = donor_slice(model, ids, key, means, 1)
    patched = forward(model, ids, donor=donor)
    assert not torch.equal(patched[2][:, 5, 5], forward(model, ids)[2][:, 5, 5])
    torch.testing.assert_close(model(ids), logits)


def test_controls_match_layers_without_reusing_heads():
    from Week_05.W05_Induction_Heads.study import select

    scores = torch.arange(36).reshape(3, 12).T
    top, low = select(scores)
    assert [i for i, j in top] == [i for i, j in low]
    assert len(set(top + low)) == 10
    assert [scores[h].item() for h in top] == list(range(35, 30, -1))
    assert all(scores[h] < scores[t] for h, t in zip(low, top))
