# Who gets the book? Activation patching in GPT-2 small

[Replication report](W06_IOI_Replication.docx) · [Research log](weekly/Wk-06-Log.md) · [Toolkit](W06_Patching_Toolkit/) · [Data](evidence/)

Changing “Mary gave a book to” to “John gave a book to” reverses the likely recipient when the sentence starts with “When John and Mary went to the store”. I measured how much of the original preference returned when I inserted selected activations from the original prompt into the swapped run.

Four subject-inhibition heads together restored the original preference on 64 of 64 swaps. A gradient estimate missed most of the effect of a separate early residual patch. On 32 new pairs, the estimate averaged −0.41 logits and the intervention averaged +6.29.

## Reproduce

Run from the project root with Python 3.11 and uv. The CPU tests use a tiny random transformer and the recorded tables. They need no model download.

```sh
uv sync --locked
.venv/bin/python -m pytest -q tests/test_w06_patching.py tests/test_w06_evidence.py
```

For the model runs, install the same additional packages used for the Week 3 checkpoint. The first run needs the public GPT-2 small weights. With the checkpoint and tokenizer cached, set `HF_HUB_OFFLINE=1`. The scripts replace the tables and figures in `Week_06/evidence/`. The final two scripts also work directly on the saved CSVs.

```sh
uv pip install transformers==4.48.3 huggingface-hub==0.36.2 safetensors==0.8.0
.venv/bin/python -m Week_03.W03_MinGPT.compare
.venv/bin/python -m Week_06.W06_Patching_Toolkit.study
.venv/bin/python -m Week_06.W06_Patching_Toolkit.paths
.venv/bin/python -m Week_06.W06_Patching_Toolkit.summarize
.venv/bin/python -m Week_06.W06_Patching_Toolkit.plot
.venv/bin/python -m pytest -q tests/test_w06_patching.py tests/test_w06_evidence.py
```

Local run `w06-ioi-gpt2-606` used [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, Python 3.11.17, PyTorch 2.5.1, NumPy 2.2.6 and three CPU threads on macOS arm64. The [Week 3 model](../Week_03/W03_MinGPT/model.py) runs in evaluation mode with float32 weights. The one-thread reference check matched all 20 next-token choices with maximum absolute logit error 0.000275. Small numerical differences across systems are expected.

## Design and evidence

- [Prompts](evidence/prompts.csv) contain 16 fixed name pairs in two orders and two templates, with roles reversed between templates. A is the original recipient, B the original giver. ABBA and BABA include the expected answer as their last letter. The input stops at “to”. Only the repeated subject changes at token 9 of 14. All names include their leading space and occupy one token. The two prefix tests add four tokens before each prompt. The prefix is identical within each pair. Jack is absent from the 32 task names.
- The margin is the next-token logit of A minus that of B on **both** inputs. A positive score favors the original recipient. A successful swap gives a negative score. Each patch effect is the patched margin minus the swapped margin. Recovery divides the mean effect by the mean original-minus-swapped gap for that context. Values can exceed 100%. Do not add effects across sites.
- [Trials](evidence/trials.csv) record 64 signed effects at each of 396 sites. Use `example` to join to the plain prompts. The sweep covers all 144 pre-projection heads at positions 9 and 13, the attention and MLP outputs at both positions in all 12 blocks, and post-block residuals at positions 9–13. Indices start at zero. A head index of −1 denotes a whole vector. [Site means](evidence/sites.csv) report gradient estimate minus measured effect as the error.
- [Group effects](evidence/effects.csv) come from simultaneous replacements at position 13. The [head lists](W06_Patching_Toolkit/study.py) follow [Wang et al., Figs. 2–3](https://arxiv.org/pdf/2211.00593#page=4). Controls L9H1, L9H2 and L10H3 match the name movers by count and layer only. The contrast subtracts their effect from the movers’ effect. Percentile intervals use 10,000 resamples of whole name pairs, seed 606. They describe variation across these names with the templates and model fixed.
- [Path tests](evidence/paths.csv) compare each of five heads with and without freezing later attention outputs at their unpatched values. MLPs and layer norms still respond. In the ABC test, three unrelated names replace all name positions in a donor prompt (seed 607, sampled without replacement). The recipient is the original clean run. The reported drop is the original margin minus the patched margin. I followed the direct path procedure in [Appendix B](https://arxiv.org/pdf/2211.00593#page=16) to check five directions from Figure 3 on a smaller dataset.
- [Interpolation](evidence/curve.csv) traces the head and residual sites with the largest absolute errors in their respective mean effects. The gradient is evaluated on the swapped input. Its dot product with the original-minus-swapped activation change gives the first-order estimate, following [Kramár et al., §2.2](https://arxiv.org/html/2403.00745v1#S2.SS2). I retain signed means. [Validation](evidence/validation.csv) retests the selected sites on eight disjoint name pairs and two new templates at the same token positions. The follow-up changes both names and wording, so it cannot isolate their individual effects.
