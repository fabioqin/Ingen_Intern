import csv
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from Week_03.W03_MinGPT.compare import REFERENCE, REVISION

from Week_03.W03_MinGPT.model import GPT, Config

from .hooks import ablate, capture

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "W04_Logit_Lens_Figures"


def repeated_tokens(model):
    rng = random.Random(17)
    sequences = torch.tensor([rng.sample(range(1000, 10000), 8) for _ in range(128)])
    ids = torch.cat((sequences, sequences[:, :4]), dim=1)
    with capture(model) as cache:
        model(ids[:64])
    patterns = torch.stack(cache["pattern"]).mean(dim=1)
    scores = patterns[:, :, [3, 4, 10]]
    with (FIGURES / "heads.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["layer", "head", "duplicate", "induction", "previous"])
        for layer, heads in enumerate(scores):
            for index, row in enumerate(heads):
                writer.writerow([layer, index, *[f"{v:.7f}" for v in row]])

    best = scores[:, :, 1].argmax().item()
    layer, head = divmod(best, model.cfg.heads)
    mean = cache["heads"][layer][:, head].mean(dim=0)
    print(f"Candidate L{layer}H{head}")

    def evaluate(label):
        logits = model(ids[64:])[:, -1]
        targets = sequences[64:, 4]
        loss = F.cross_entropy(logits, targets)
        hits = (logits.argmax(dim=-1) == targets).sum()
        print(f"{label} loss={loss:.6f} hits={hits}/64")

    evaluate("clean")
    with ablate(model, layer, head):
        evaluate("zero")
    with ablate(model, layer, head, mean):
        evaluate("mean")


def recall(model, tokenizer):
    with (HERE / "capitals.csv").open() as file:
        pairs = list(csv.DictReader(file))
    with (FIGURES / "ranks.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        layers = [f"L{i}" for i in range(model.cfg.layers)]
        writer.writerow(["country", "first_token_id", "tokens", *layers])
        for pair in pairs:
            prompt = f"The capital of {pair['country']} is"
            ids = tokenizer.encode(
                prompt, add_special_tokens=False, return_tensors="pt"
            )
            answer = tokenizer.encode(" " + pair["capital"], add_special_tokens=False)
            with capture(model) as cache:
                final = model(ids)[0, -1]
            states = torch.cat(cache["residual"])
            scores = F.linear(model.ln_f(states), model.wte.weight)
            torch.testing.assert_close(scores[-1], final, atol=0.001, rtol=0)
            ranks = 1 + (scores > scores[:, [answer[0]]]).sum(dim=1)
            writer.writerow([pair["country"], answer[0], len(answer), *ranks.tolist()])


@torch.inference_mode()
def main():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(1)
    model = GPT(Config()).eval()
    model.load_reference(GPT2LMHeadModel.from_pretrained(REFERENCE, revision=REVISION))
    tokenizer = GPT2TokenizerFast.from_pretrained(REFERENCE, revision=REVISION)
    FIGURES.mkdir(exist_ok=True)
    repeated_tokens(model)
    recall(model, tokenizer)
    for name in ("heads.csv", "ranks.csv"):
        print(name)
        print((FIGURES / name).read_text())


if __name__ == "__main__":
    main()
