import json

import torch

from .model import GPT, Config

REFERENCE = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
TOLERANCE = 0.001
PROMPTS = (
    "Hello",
    " Hello",
    "hello",
    "Hello!",
    "The train leaves at",
    "The train leaves at ",
    "First line\nSecond line",
    "one  two",
    "I can't find the key.",
    "12 + 7 =",
    "Price: $19.95",
    "café",
    "北京",
    "The red door was",
    "On Monday morning,",
    "if x == 3:",
    "(north, east, south)",
    "Rain fell. Then",
    "echo echo echo",
    "She asked, “Why?”",
)


@torch.inference_mode()
def main():
    import transformers
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(1)
    tokenizer = GPT2TokenizerFast.from_pretrained(REFERENCE, revision=REVISION)
    ref = GPT2LMHeadModel.from_pretrained(
        REFERENCE, revision=REVISION, attn_implementation="eager"
    ).eval()
    model = GPT(Config()).eval()
    model.load_reference(ref)
    rows = []
    for prompt in PROMPTS:
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        expected = ref(ids, use_cache=False).logits
        actual = model(ids)
        diff = (actual - expected).abs()
        rows.append(
            {
                "prompt": prompt,
                "ids": ids[0].tolist(),
                "maximum": diff.max().item(),
                "mean": diff.mean().item(),
                "top1": bool(actual[0, -1].argmax() == expected[0, -1].argmax()),
            }
        )
    print("W03_PARITY " + json.dumps(rows), flush=True)
    print(f"torch={torch.__version__} transformers={transformers.__version__}")
    assert all(row["maximum"] <= TOLERANCE for row in rows)


if __name__ == "__main__":
    main()
