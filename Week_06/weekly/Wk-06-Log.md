# Week 6 research log

The second-largest effect in my patching experiment ranked 42nd out of 396 by gradient attribution. If I had checked only the top 20 estimates, I would have missed it.

I started with “When John and Mary went to the store, Mary gave a book to”. GPT-2 small preferred John. When I changed the second Mary to John, it preferred Mary. I measured the logit for John minus the logit for Mary in both runs. Across 64 pairs, changing the giver moved the average margin from +3.58 to −3.56.

I tested whether I could save time by ranking sites by the absolute value of their mean estimated effect. One backward pass gave me estimates for all 396 sites. I could check that shortcut on a small model, so I also replaced each activation with its value from the original sentence and measured the change directly.

At the giver’s name, the gradient predicted a gain of 0.33 logits for the residual stream after block 0. The full replacement gained 7.15. I checked the implementation against finite differences on a tiny transformer. The gradient matched the local slope. Then I tried partial replacements on GPT-2. At 1% the change was only 0.004 logits. By halfway it had reached 3.55, while the straight line predicted 0.17. The response grew much faster in the middle.

I had picked the largest residual discrepancy after seeing the results. To check whether it would recur, I kept the site fixed and used 16 new names in two new sentence frames. Every one of the 32 patches increased the margin. The gradient pointed the wrong way on 22 of them. The average estimate was −0.41 and the actual gain was +6.29.

I’ll use gradients to choose which heads to inspect first and keep a separate check for early residual states with small estimates. A whole residual vector can carry the identity of the giver. Restoring it tells me where that information was available, but leaves open which components used it. I’d next vary the distance between the names and the final word. All four templates here put those tokens in exactly the same positions.

## Run record

- Branch `main`, experiment `w06-ioi-gpt2-606`, [code and data at 3bd65b2](https://github.com/fabioqin/Ingen_Intern/commit/3bd65b20ecc9902e45751177a6c86e887d566b60).
- Local checks passed for all 33 tests, including 11 for Week 6. A second CPU run reproduced all seven CSVs byte for byte. [GitHub Actions run for the code and data](https://github.com/fabioqin/Ingen_Intern/actions/runs/51539845742).
- [Report](../W06_IOI_Replication.docx), [reproduction steps](../README.md#reproduce), [interpolation](../evidence/curve.csv) and [follow-up](../evidence/validation.csv).
