import pytest
import torch

from Week_03.W03_MinGPT.model import GPT, Config


def test_shapes_mask_and_sampling():
    torch.manual_seed(17)
    cfg = Config(vocab=19, context=8, width=12, heads=3, layers=2)
    model = GPT(cfg).eval()
    ids = torch.randint(cfg.vocab, (2, 6))
    x = model.wte(ids) + model.wpe(torch.arange(6))
    assert x.shape == (2, 6, 12)
    block = model.h[0]
    assert block.attn.c_attn(x).shape == (2, 6, 36)
    assert block.mlp.c_fc(x).shape == (2, 6, 48)
    for module in (block.ln_1, block.attn, block.ln_2, block.mlp, block, model.ln_f):
        assert module(x).shape == x.shape
    scores = model(ids)
    assert scores.shape == (2, 6, 19)
    changed = ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % cfg.vocab
    torch.testing.assert_close(scores[:, :3], model(changed)[:, :3], atol=0, rtol=0)
    greedy = model.generate(ids, 4)
    assert greedy.shape == (2, 10)
    assert torch.equal(greedy[:, 6], scores[:, -1].argmax(dim=-1))
    rng = torch.Generator()
    a = model.generate(ids, 4, temperature=0.8, generator=rng.manual_seed(3))
    b = model.generate(ids, 4, temperature=0.8, generator=rng.manual_seed(3))
    assert torch.equal(a, b)
    scores.sum().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


def test_reference_layout():
    hf = pytest.importorskip("transformers")
    torch.manual_seed(17)
    cfg = Config(vocab=19, context=8, width=12, heads=3, layers=2)
    ref_cfg = hf.GPT2Config(
        vocab_size=cfg.vocab,
        n_positions=cfg.context,
        n_embd=cfg.width,
        n_layer=cfg.layers,
        n_head=cfg.heads,
    )
    ref_cfg._attn_implementation = "eager"
    ref = hf.GPT2LMHeadModel(ref_cfg).eval()
    model = GPT(cfg).eval()
    model.load_reference(ref)
    ids = torch.tensor([[1, 3, 7, 2]])
    with torch.no_grad():
        expected = ref(ids).logits
        torch.testing.assert_close(model(ids), expected, rtol=0, atol=1e-6)
        square = model.h[0].attn.c_proj.weight
        square.copy_(square.T.contiguous())
        error = (model(ids) - expected).abs().max().item()
        print(f"W03_LAYOUT untransposed_max={error:.8f}")
        assert error > 1e-6
