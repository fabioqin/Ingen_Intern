import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import GPT, Config

CORPUS = (
    "the bell rings at dawn. the gate opens at noon. "
    "the bell rings at noon. the gate closes at dusk. "
    "the bell rings at dusk. the gate opens at dawn. "
)
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "W03_Model_Checkpoints" / "toy.pt"


def train(path):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    alphabet = sorted(set(CORPUS))
    data = torch.tensor([alphabet.index(c) for c in CORPUS])
    cfg = Config(vocab=len(alphabet), context=16, width=32, heads=4, layers=2)
    model = GPT(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    offsets = torch.arange(cfg.context)
    probe = data[: cfg.context].unsqueeze(0)
    target = data[1 : cfg.context + 1]
    with torch.no_grad():
        initial = F.cross_entropy(model(probe)[0], target).item()
    for _ in range(100):
        starts = torch.randint(len(data) - cfg.context, (8, 1))
        windows = starts + offsets
        logits = model(data[windows])
        loss = F.cross_entropy(logits.flatten(0, 1), data[windows + 1].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_logits = model(probe)
        final = F.cross_entropy(final_logits[0], target).item()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": asdict(cfg), "alphabet": alphabet, "state": model.state_dict()}, path
    )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = GPT(Config(**saved["config"])).eval()
    restored.load_state_dict(saved["state"])
    torch.testing.assert_close(restored(probe), final_logits, rtol=0, atol=0)
    sample = restored.generate(probe, 32)[0].tolist()
    print(f"W03_TOY initial={initial:.6f} final={final:.6f} reload=exact")
    print("W03_SAMPLE " + "".join(saved["alphabet"][i] for i in sample))
    if final >= initial:
        raise AssertionError("training loss did not fall")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    train(parser.parse_args().out)
