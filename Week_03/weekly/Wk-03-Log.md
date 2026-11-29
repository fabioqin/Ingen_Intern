# Week 3 research log

I built a decoder-only Transformer and loaded the GPT-2 small weights. I used the same token IDs in both models and compared the logits at every position. I considered comparing generated sentences first. Two models can pick the same word while assigning different scores to the rest of the vocabulary. I chose the largest absolute logit difference as the pass criterion and set the threshold to 0.001 before the run.

The hardest weight to check was the attention output projection. Its matrix is square, so it fits the target layer in either direction. I tested this on a small reference model with a fixed seed. I loaded the weights, checked the logits, then deliberately reversed the first block’s output projection. Every dimension still matched. The largest logit error rose to 0.02779299. The loader now transposes each reference projection by name, including the square one. I kept the reversed-weight case in the test.

I ran the full model on 20 prompts. The largest difference was 0.000263214 on the prompt with a space before “Hello.” Both models chose the same next token on all 20. The tokenizer gave “Hello” and “ Hello” different IDs. I kept both prompts and added a trailing-space pair so I could check both ends of the input. I also changed the last three tokens in a separate test. The logits at the first three positions stayed identical.

For the training check, I used a short passage about a bell and a gate. I trained two blocks for 100 updates with seed 17. Loss on the same 16 positions fell from 17.219967 to 0.917714. I saved the weights, loaded them into a fresh model and got identical logits on that window. The sample still repeated parts of “dusk.” The loss measures fit to one training window. For a follow-up, I would use longer prompts near the context limit and check the first position where the models cross the same tolerance.

[Code commit](https://github.com/fabioqin/Ingen_Intern/commit/525b382f640bf138e21d79d445a3ef838e40bdbf) · [Experiment run](https://github.com/fabioqin/Ingen_Intern/actions/runs/46221091656) · [Logit report](../W03_Logit_Match_Report.md) · [Residual stream notes](../W03_Residual_Stream_Notes.pdf)
