# Induction heads in GPT-2 small

[Report](W05_Replication_Report.docx) · [Research log](weekly/Wk-05-Log.md) · [Head scores](evidence/heads.csv) · [Ablations](evidence/effects.csv) · [Training checkpoints](evidence/phase.csv)

I repeated random blocks of 8, 25 and 100 tokens. For each token in the second copy, I measured attention to the token that followed its first occurrence. I excluded the last query because it has no next target. The control keeps the same second block and replaces the first with unrelated tokens.

On 64 fresh pairs of identical 100-token blocks, I replaced head outputs at every position with means from 32 separate sequences.

| Heads replaced | Correct out of 6,336 | Loss in nats per token |
|---|---:|---:|
| None | 6,270 | 0.191 |
| L5H5, L6H9 and L7H10 | 6,033 | 0.397 |
| Those three plus L5H1 and L7H2 | 1,974 | 6.030 |
| Five low-scoring heads in the same layers | 6,274 | 0.185 |

## Reproduce

Run from the repository root. The first script uses the [Week 3 checkpoint](../Week_03/W03_MinGPT/compare.py). The second measures the training curve on 18 [Pythia-14M checkpoints](W05_Induction_Heads/pythia_revisions.json).

```sh
uv sync --locked
uv pip install transformers==4.48.3
.venv/bin/python -m pytest -q tests/test_w05_induction.py
.venv/bin/python -m Week_05.W05_Induction_Heads.study
.venv/bin/python -m Week_05.W05_Induction_Heads.phase
```

For block length D, the test seed is 5000 + D and the calibration seed is 6000 + D. The follow-up uses seeds 7100 and 8100. Loss changes are relative to the clean run on the same inputs. The 95% intervals resample whole sequences 10,000 times with seed 905. K and Q transfer only the keys or queries of L5H5 after replacing the named upstream head.

The raw and centered columns give target projections for the 100-token replication of [Wang et al., Appendix F](https://openreview.net/pdf/1e69126a0944a99f44e32245d87e213a30cc2eb2.pdf#page=15). The training curve follows [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) with a separate model and a synthetic task. Gain is independent loss minus repeated loss on 64 pairs of 25-token blocks, seed 505.
