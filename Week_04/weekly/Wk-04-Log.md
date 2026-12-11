# Week 4 research log

I wanted to see how much one attention head helps GPT-2 finish a repeated sequence. I started with eight random tokens and repeated the first four. When the model saw the fourth token again, I checked how much attention went to the token that followed it the first time.

I scored all 144 heads on 64 examples. L5H5 gave that position 92.14% of its attention on average. L7H10 came second at 83.42%. I picked L5H5 and saved its average output at the last position. I used a fresh set of 64 examples for the next test.

I first ran the model with the head intact. Then I replaced its output with zeros and ran the same examples again. For the third run, I used the average output from the first set. I changed only the last position, just before the attention layer combined the heads.

I would have missed the difference if I had only counted correct answers. All three runs got 62 out of 64 right. The average loss went from 1.1635 to 1.2977 with zeros and 1.2798 with the mean. On average, the model gave the right answer a lower log probability in both runs.

I’ll use the mean as my default. It keeps the head’s average contribution while removing the part that varies with the input. I’ll keep zero as a second check. The gap between the two runs was about 0.018 nats. I want to see whether that gap holds when I change the repeat distance. In this test the right token was always seven positions back.

I also tracked the first token of each capital across 50 prompts. For Germany, Berlin ranked first at block 10 and second at the final block. For Italy, Rome moved from second to first. I’ll keep the full rank history for each prompt. Those two examples moved in opposite directions over the same block.

[Code](https://github.com/fabioqin/Ingen_Intern/commit/c48101ed3daa15112fd127831a6a8a08162af636) · [Experiment](https://github.com/fabioqin/Ingen_Intern/actions/runs/48707505279) · [Results](../W04_Head_Taxonomy.md)
