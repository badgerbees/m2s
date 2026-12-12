## TinyStories task quality

Held-out validation PPL is **32.72** over 110,538 BPE targets from 512 stories. The validation target is below 6.0. Likelihood uses exact PyTorch logits with the checkpoint’s training temperature. Story windows score each next-token target once with up to 96 input tokens. The split excludes the validation prefix used during checkpoint selection.

Across 64 held-out prompts, **Rep-4 is 13.37%** and **Distinct-2 is 22.04%**. Rep-4 counts duplicate four-gram occurrences within a completion. Distinct-2 divides unique bigrams by all bigrams across completions. Both use case-folded words and stop the generated text at the first end-of-story token.

Verilator matched **100%** of 4,128 PyTorch token replies and 8,454,144 logits, including the independent cache-boundary replay. The prompt suite decoded 3,072 tokens at 22,875 / 28,594 tokens/s at assumed 200 / 250 MHz clocks. Each prompt uses 16 BPE tokens and a 48-token greedy budget.

The hardware text comes from captured RTL replies at five evenly spaced prompt indices.

**Prompt 1**

> Once upon a time, there was a lively cat named Kitty.

**Hardware output**

> Kitty loved to play with her toy. One day, Kitty saw a big dog. Kitty wanted to help her toy. She wanted to help her toy. She thought it was a big and had a big dog to eat. She wanted to

**Prompt 2**

> Once upon a time, there was a lively little girl named Lily

**Hardware output**

> . She had a big maze to eat. She had a big maze of fun. She had a lot of fun day. She had a lot of fun day long. She had a lot of fun day on her head

**Prompt 3**

> Once upon a time, there was a little girl named Mia. Mia had

**Hardware output**

> a big maze to play with her toy. She had a big maze. She had a big maze to eat. She had a big maze. She had a lot of fun day. She was so

**Prompt 4**

> Once upon a time, there was a kind boy named Tim. Tim had

**Hardware output**

> a big red toy. He had a big toy. He wanted to eat it. Tim was very sad. He wanted to eat the toy.
> One day, Tim saw a big dog named Max. Tim wanted to help his toy.

**Prompt 5**

> Once upon a time, there was a little fish named Fin. Fin was

**Hardware output**

> a little fish to play with his friends. They had a big fish to eat a big fish in the fish. They liked to play with his friends. They had a fun day long fish to eat.
