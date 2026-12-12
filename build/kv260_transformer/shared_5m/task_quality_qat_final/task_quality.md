## TinyStories task quality

This checkpoint used 13,000 additional QAT steps after the frozen baseline. Its checkpoint-selection PPL was 11.88.

Held-out validation PPL is **16.83** over 110,538 BPE targets from 512 stories. The validation target is below 6.0. Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. Story windows score each next-token target once with up to 96 input tokens. The split excludes the validation prefix used during checkpoint selection.

Across 64 held-out prompts, **Rep-4 is 11.26%** and **Distinct-2 is 26.74%**. Rep-4 counts duplicate four-gram occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. Both use case-folded words and stop the generated text at the first end-of-story token.

Verilator matched **100%** of 4,128 PyTorch token replies and 8,454,144 logits, including the independent cache-boundary replay. The prompt suite decoded 3,072 tokens at 22,875 / 28,594 tokens/s at assumed 200 / 250 MHz clocks. Each prompt uses 16 BPE tokens and a 48-token greedy budget.

Yosys mapped 27,396 native LUT6 cells, 103,838 total LUT cells, 64 URAM288s and 74 BRAM36 equivalents.

The hardware text comes from captured RTL replies at five evenly spaced prompt indices.

**Prompt 1**

> Once upon a time, there was a lively cat named Kitty.

**Hardware output**

> Kitty loved to play with her friends. One day, Kitty saw a big tree. She wanted to play with it.
> Kitty asked her friends, "Can I play with you?" The bird said, "Yes, I can play

**Prompt 2**

> Once upon a time, there was a lively little girl named Lily

**Hardware output**

> . Lily loved to play with her friends. One day, she found a big, red ball on the ground. She was very happy.
> Lily wanted to play with her ball, but she was not scared. She asked her mom,

**Prompt 3**

> Once upon a time, there was a little girl named Mia. Mia had

**Hardware output**

> a big red ball. She loved to play with her ball and play with her ball. One day, Mia went to the park. She saw a big tree. It was a little bird. The bird was very happy.
> Mia wanted

**Prompt 4**

> Once upon a time, there was a kind boy named Tim. Tim had

**Hardware output**

> a big red ball. He loved to play with his ball and play with his ball. One day, Tim saw a big red ball on the ground. He wanted to play with it.
> Tim went to the ball and said, "

**Prompt 5**

> Once upon a time, there was a little fish named Fin. Fin was

**Hardware output**

> a very big, red fish. He loved to play with his friends. One day, Fin saw a big tree. It was a little bird. The bird was very happy.
> Fin wanted to play with the bird. He saw a
