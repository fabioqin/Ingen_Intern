"""Compare repetition across Pythia-14M checkpoints on the same 64 inputs."""

import json
from pathlib import Path

import pandas as pd
import torch

from .study import OUT, induction, losses, pairs


def measure(model, ids):
    scores, loss = [], []
    for x in ids.split(8):
        result = model.gpt_neox(x, output_attentions=True, use_cache=False)
        scores.append(torch.stack([induction(p) for p in result.attentions], 1))
        logits = model.embed_out(result.last_hidden_state[:, 25:-1])
        loss.append(losses(logits, x[:, 26:]))
    return torch.cat(scores).mean(0), torch.cat(loss)


@torch.inference_mode()
def main():
    from transformers import GPTNeoXForCausalLM

    torch.set_num_threads(2)
    revisions = Path(__file__).with_name("pythia_revisions.json")
    aa, ba = pairs(64, 25, 505, 49000)
    rows = []
    for step, sha in json.loads(revisions.read_text()).items():
        model = GPTNeoXForCausalLM.from_pretrained(
            "EleutherAI/pythia-14m",
            revision=sha,
            use_safetensors=True,
            attn_implementation="eager",
        ).eval()
        scores, repeat = measure(model, aa)
        control, independent = measure(model, ba)
        i, j = divmod(scores.argmax().item(), scores.size(1))
        rows.append(
            dict(
                step=step,
                head=f"L{i}H{j}",
                peak=scores[i, j].item(),
                control=control[i, j].item(),
                gain=(independent - repeat).mean().item(),
            )
        )
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "phase.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
