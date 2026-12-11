# GPT-2 small attention heads

I scored all 144 heads on 64 sequences. Each sequence had eight distinct token IDs followed by a repeat of the first four. For `A B C D E F G H A B C D`, I measured where the last D looked. Each score is the mean attention weight at one position. Layer and head indices start at zero.

| Behavior | Position | Best head | Score | Second head | Score |
|---|---|---|---:|---|---:|
| Earlier copy of D | 3 | L3H0 | 0.6392 | L0H5 | 0.6145 |
| Token after the first D (E) | 4 | L5H5 | 0.9214 | L7H10 | 0.8342 |
| Previous token (C) | 10 | L4H11 | 0.9927 | L6H8 | 0.6395 |

[All head scores](W04_Logit_Lens_Figures/heads.csv)

## L5H5 ablation

On 64 new sequences, I replaced the 64 values from L5H5 at the last position before the attention output projection. The mean came from the first 64 sequences at the same position. The target was E.

| Head output | Mean cross-entropy (nats) | Correct next token |
|---|---:|---:|
| Original | 1.163453 | 62/64 |
| Zero | 1.297692 | 62/64 |
| Mean | 1.279810 | 62/64 |

L5H5 is an induction candidate. The repeat distance was fixed at eight tokens. A head that looks back seven positions could score well here.

## Logit lens

I used “The capital of {country} is” for [50 countries](W04_Instrumentation/capitals.csv). After each block, I applied the final layer norm and vocabulary projection to the last position. I ranked the first token of each answer, including its leading space. Sixteen capitals used multiple tokens.

![Median rank and top 1 and top 10 counts across 12 blocks](W04_Logit_Lens_Figures/recall.png)

The target ranked first on 20 prompts at block 10 and four at block 11. For France, Paris moved from rank 52 at block 8 to 2, 2 and 5. The untuned lens uses the final readout at every block. Early scores depend on how well that readout fits each block.

[Per-prompt ranks](W04_Logit_Lens_Figures/ranks.csv)

## Reproduce

Run from the repository root. The study uses the Week 3 checkpoint, CPU float32 and seed 17 for token sampling.

```sh
uv sync --locked
uv pip install transformers==4.48.3
.venv/bin/python -m pytest -q tests/test_w04_hooks.py
.venv/bin/python -m Week_04.W04_Instrumentation.study
.venv/bin/python -m Week_04.W04_Instrumentation.plot
```
