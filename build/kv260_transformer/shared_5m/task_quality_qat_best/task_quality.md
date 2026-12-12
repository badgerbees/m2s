## TinyStories task quality

This checkpoint used 8,500 additional QAT steps after the frozen baseline. Its checkpoint-selection PPL was 13.06.

Held-out validation PPL is **18.87** over 110,538 BPE targets from 512 stories. The validation target is below 6.0. Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. Story windows score each next-token target once with up to 96 input tokens. The split excludes the validation prefix used during checkpoint selection.

Across 64 held-out prompts, **Rep-4 is 15.18%** and **Distinct-2 is 26.13%**. Rep-4 counts duplicate four-gram occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. Both use case-folded words and stop the generated text at the first end-of-story token.

Verilator matched **100%** of 4,128 PyTorch token replies and 8,454,144 logits, including the independent cache-boundary replay. The prompt suite decoded 3,072 tokens at 22,875 / 28,594 tokens/s at assumed 200 / 250 MHz clocks. Each prompt uses 16 BPE tokens and a 48-token greedy budget.

Yosys mapped 27,396 native LUT6 cells, 103,838 total LUT cells, 64 URAM288s and 74 BRAM36 equivalents.

The hardware text comes from captured RTL replies at five evenly spaced prompt indices.

**Prompt 1**

> Once upon a time, there was a lively cat named Kitty.

**Hardware output**

> Kitty loved to play with her ball. One day, Kitty saw a big ball on the ground. She wanted to play with it.
> Kitty said, "I can play with my ball, Kitty! I can play with it!"

**Prompt 2**

> Once upon a time, there was a lively little girl named Lily

**Hardware output**

> . She liked to play with her toy car, a big, soft ball. One day, she saw a big, pretty ball. She wanted to play with it.
> Lily said, "I can play with this ball, but you

**Prompt 3**

> Once upon a time, there was a little girl named Mia. Mia had

**Hardware output**

> a toy car. She liked to play with her toy car. One day, Mia was very happy. She wanted to play with her toy car, so she said, "I can play with it, Mia. I can play with it

**Prompt 4**

> Once upon a time, there was a kind boy named Tim. Tim had

**Hardware output**

> a big, strong ball. Tim liked to play with his ball. He was very happy. Tim said, "Thank you, Tim, for helping me." Tim and his friends were happy. They all played together together.

**Prompt 5**

> Once upon a time, there was a little fish named Fin. Fin was

**Hardware output**

> a little fish who liked to play with his friends. One day, Fin wanted to play with his friends.
> As he went to the fish, he saw a big fish. The fish wanted to play with his friends. But he said
