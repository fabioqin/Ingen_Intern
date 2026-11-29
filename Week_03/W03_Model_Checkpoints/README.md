# Toy checkpoint

Run from the repository root.

```sh
uv sync --locked
uv run python -m Week_03.W03_MinGPT.train
```

Output: `Week_03/W03_Model_Checkpoints/toy.pt`. The checkpoint contains the weights, model configuration and character list. Use `--out PATH` to select another file.

| Setting | Value |
|---|---|
| Data | The short passage in `train.py` |
| Tokens | Characters in sorted order |
| Seed | 17 |
| Model | 2 blocks, 4 heads, width 32, context 16 |
| Training | CPU, 1 thread, 100 updates, batch size 8 |
| Optimizer | AdamW, learning rate 0.003, weight decay 0.01 |
| Probe | First 16 characters, shifted one character for targets |
| Probe cross-entropy | 17.219967 before training, 0.917714 after training |
| Reload | All probe logits matched exactly |

[Training script](../W03_MinGPT/train.py) · [Run 46221091656](https://github.com/fabioqin/Ingen_Intern/actions/runs/46221091656)
