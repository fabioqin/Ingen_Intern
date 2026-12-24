I used the GPT-2 model from Week 3 to see how it picks a name at the end of a sentence. I started with “When John and Mary went to the store, Mary gave a book to …” The model picked John. I changed the second Mary to John and ran it again. This time it picked Mary.

I tried 16 pairs of names. I switched the order of the first two names and used two sentence patterns. I subtracted the original giver’s logit from the original recipient’s each time, even after I changed the giver. The average difference went from 3.58 to −3.56.

I wanted to see if I could use the gradients to decide which parts of the model to test first. I tested 396 combinations of components and token positions. At each one I compared the estimate with the change I got when I put the original value back into the second run.

The biggest difference was at the name I changed. After the first block, the gradient gave me an estimate of 0.33 logits. Replacing the whole residual vector raised the score by 7.15.

I mixed in a little of the original vector at a time. At 1% the score barely moved. Halfway through, it had already gone up by 3.55 logits. The estimate at that point was 0.17. The slope near the starting point missed most of the change in the middle.

I tried the same position on 32 more pairs with different names and sentences. The score went up on all 32. The gradient predicted a decrease on 22 of them.

I would still use the gradients to pick heads to check first. For the residual stream I would also test a few positions with small estimates. The names were always the same distance apart in this experiment. Next I would change that distance and see if the same heads still matter.

https://github.com/fabioqin/Ingen_Intern/commit/3bd65b20ecc9902e45751177a6c86e887d566b60

https://github.com/fabioqin/Ingen_Intern/actions/runs/51539845742
