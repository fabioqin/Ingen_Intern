import pytest
import torch
from torch.nn import functional as F

from Week_03.W03_MinGPT.model import GPT, Config
from Week_04.W04_Instrumentation.hooks import ablate, capture


def test_hook_locations_and_ablation():
    torch.manual_seed(17)
    model = GPT(Config(vocab=20, context=8, width=12, heads=3, layers=2)).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5], [2, 4, 6, 8, 10]])
    clean = model(ids)
    with capture(model) as cache:
        torch.testing.assert_close(model(ids), clean)
    x = model.wte(ids) + model.wpe(torch.arange(5))
    for i, block in enumerate(model.h):
        pattern = cache["pattern"][i]
        heads = cache["heads"][i]
        assert pattern.shape == (2, 3, 5)
        assert heads.shape == (2, 3, 4)
        assert cache["residual"][i].shape == (2, 12)
        q, k, v = (
            t.reshape(2, 5, 3, 4).transpose(1, 2)
            for t in block.attn.c_attn(block.ln_1(x)).chunk(3, -1)
        )
        scores = (q[:, :, -1:] @ k.transpose(-1, -2)) / 2
        torch.testing.assert_close(pattern, scores.squeeze(2).softmax(-1))
        torch.testing.assert_close(heads, (pattern.unsqueeze(2) @ v).squeeze(2))
        x = block(x)
        torch.testing.assert_close(cache["residual"][i], x[:, -1])
    readout = F.linear(model.ln_f(cache["residual"][-1]), model.wte.weight)
    torch.testing.assert_close(readout, clean[:, -1])

    for baseline in (None, cache["heads"][1][:, 1].mean(0)):
        with ablate(model, 1, 1, baseline), capture(model) as changed:
            output = model(ids)
        expected = cache["heads"][1].clone()
        expected[:, 1] = 0 if baseline is None else baseline
        torch.testing.assert_close(changed["heads"][1], expected)
        torch.testing.assert_close(changed["heads"][0], cache["heads"][0])
        torch.testing.assert_close(output[:, :-1], clean[:, :-1])
        assert not torch.equal(output[:, -1], clean[:, -1])
    torch.testing.assert_close(model(ids), clean)
    assert all(len(values) == 2 for values in cache.values())
    with pytest.raises(ValueError), ablate(model, 1, 1, torch.zeros(3)):
        pass
