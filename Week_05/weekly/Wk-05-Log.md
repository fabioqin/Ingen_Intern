# Week 5 research log

In Week 4, L5H5 gave the earlier continuation 92% of its attention on average. The answer was always seven positions back. A head that simply counted backward could have looked just as good. I wanted to see whether L5H5 would follow a repeated token when I moved the answer.

I scored all 144 heads in GPT-2 small on blocks of 8, 25 and 100 random tokens. I repeated each block once. For the control, I kept the entire second block and replaced the first with unrelated tokens. That kept the positions and correct answers fixed.

At a distance of 100, L5H5 gave the earlier continuation 92.6% of its attention on repeated inputs and about 0.1% on the controls. I expected a large loss increase when I replaced the head’s output with the average from 32 other sequences. Instead, loss went from 0.1857 to 0.1840 nats per token. The paired interval included zero. Setting the same output to zero raised loss to 0.2241.

The strongest evidence came from a follow-up. I took the five highest-scoring heads at distance 100 and tested them on 64 fresh sequences. The intact model got 6,270 of 6,336 predictions right. Replacing all five outputs with their means left 1,974 correct. Loss rose on every sequence, by 5.84 nats per token on average. The 95% bootstrap interval was 5.68 to 5.99. Replacing five low-scoring heads from the same layers left 6,274 correct.

No individual replacement cost even one percentage point of accuracy. Other heads may compensate, and the control heads could differ in output size. I also changed the keys that L5H5 received after disrupting L4H11. Its attention score fell from 0.926 to 0.575, yet loss increased by just 0.0083. A visible change in attention can have a small effect on the final answer.

I’ll keep the group intervention as my main test and report both replacement methods for individual heads. Random repetition gives each cue a predictable continuation. Next I’d give the same cue two different continuations and vary the surrounding words. If the model keeps copying the most recent answer, that would narrow what I can claim about contextual learning.

[Code](https://github.com/fabioqin/Ingen_Intern/commit/c0fc73427c9b4d4319f5e6991ea550c58b0a1e34) · [Checks](https://github.com/fabioqin/Ingen_Intern/actions/runs/50310836234) · [Report](../W05_Replication_Report.docx) · [Results](../evidence/effects.csv)
