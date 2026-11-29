# GPT-2 small logit match

All 20 prompts passed on CPU in float32. The largest absolute error was 0.000263214. The final-position top token matched on every prompt.

Reference: `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`. PyTorch 2.5.1+cpu, Transformers 4.48.3, eager attention, one CPU thread. Both models ran in evaluation mode. The threshold was 0.001 absolute error over every position and all 50,257 vocabulary entries.

## Results

Prompts use JSON string notation to show spaces and line breaks. Each row covers one forward pass.

| Prompt | Token IDs | Max abs. error | Mean abs. error |
|---|---|---:|---:|
| `"Hello"` | 15496 | 0.000190735 | 0.000151308 |
| `" Hello"` | 18435 | 0.000263214 | 0.000215055 |
| `"hello"` | 31373 | 0.000034332 | 0.000010810 |
| `"Hello!"` | 15496, 0 | 0.000160217 | 0.000075170 |
| `"The train leaves at"` | 464, 4512, 5667, 379 | 0.000000000 | 0.000000000 |
| `"The train leaves at "` | 464, 4512, 5667, 379, 220 | 0.000000000 | 0.000000000 |
| `"First line\nSecond line"` | 5962, 1627, 198, 12211, 1627 | 0.000000000 | 0.000000000 |
| `"one  two"` | 505, 220, 734 | 0.000061035 | 0.000028018 |
| `"I can't find the key."` | 40, 460, 470, 1064, 262, 1994, 13 | 0.000000000 | 0.000000000 |
| `"12 + 7 ="` | 1065, 1343, 767, 796 | 0.000000000 | 0.000000000 |
| `"Price: $19.95"` | 18124, 25, 720, 1129, 13, 3865 | 0.000000000 | 0.000000000 |
| `"café"` | 66, 1878, 2634 | 0.000061035 | 0.000014521 |
| `"北京"` | 44293, 245, 12859, 105 | 0.000000000 | 0.000000000 |
| `"The red door was"` | 464, 2266, 3420, 373 | 0.000000000 | 0.000000000 |
| `"On Monday morning,"` | 2202, 3321, 3329, 11 | 0.000000000 | 0.000000000 |
| `"if x == 3:"` | 361, 2124, 6624, 513, 25 | 0.000000000 | 0.000000000 |
| `"(north, east, south)"` | 7, 43588, 11, 7627, 11, 5366, 8 | 0.000000000 | 0.000000000 |
| `"Rain fell. Then"` | 31443, 3214, 13, 3244 | 0.000000000 | 0.000000000 |
| `"echo echo echo"` | 30328, 9809, 9809 | 0.000083923 | 0.000027946 |
| `"She asked, “Why?”"` | 3347, 1965, 11, 564, 250, 5195, 30, 447, 251 | 0.000000000 | 0.000000000 |

## Tokenization and sampling

GPT-2 byte-level BPE encoded each prompt once. Both models received the same IDs, with no padding or added special tokens. The leading space changed `Hello` from token 15496 to 18435. The trailing space after `at` added token 220.

Greedy decoding takes the highest logit. At positive temperature, the sampler divides logits by temperature, applies softmax and draws a token. That draw depends on the random seed. The table uses logits before sampling.

## Reproduce

From the repository root:

```sh
uv sync --locked
uv pip install transformers==4.48.3
.venv/bin/python -m pytest -qs tests/test_w03_gpt.py
.venv/bin/python -m Week_03.W03_MinGPT.compare
```

[Run 46221091656](https://github.com/fabioqin/Ingen_Intern/actions/runs/46221091656)
