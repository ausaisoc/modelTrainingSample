# The 100M English run

The 100M experiment uses `--size isolated`. It retains the 100,279,936 parameters, two passes through eight blocks, 512-token context, learned sparse retrieval and shared plus routed experts. When loading a raw checkpoint, use the preset you trained with.

## Decisions from the architecture review

[Alloy-161M-Base-Preview](https://huggingface.co/Lantern-Field/Alloy-161M-Base-Preview) distributes its 16 layers across eight recurrent mixers, five gated convolutions and three full attention layers. It trained on 11.85B active targets and extended context in stages. Our base uses about 347M positions. In our delta blocks, causal depthwise convolutions already provide local mixing. Replacing complete layers would change the parameter allocation and make it harder to isolate the effect of attention.

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) uses 30 layers, width 576, nine query heads, three KV heads and tied embeddings. We already share the embedding matrix and use grouped-query attention. [SmolLM3](https://huggingface.co/blog/smollm3) motivates two changes here. We isolate documents within a packed example and exempt the tied embedding matrix from weight decay. The latter is a stability hypothesis. We have no independent estimate of its effect on this model.

Each EOS in the pretraining input begins a new segment. It can predict the new document's first token. The preceding token can still predict EOS. Convolution taps from another segment are zeroed. The recurrent update masks both incoming state and within-chunk contributions after a boundary. Attention excludes keys outside the current document, and a four-token index block that straddles a boundary supplies no score bias. Instruction turns stay connected because a reply end marker belongs to the same conversation.

## Matched-checkpoint comparison

Using the same step-500 base weights, change only the tokens preceding a boundary, at positions 31, 32, 33, 127 and 149, and measure the largest change over all 50,000 final logits. The validation sample uses the same 8,192 prediction targets for all variants. To reproduce with another compatible 100M checkpoint, run `"$bin" compare --checkpoint path/to/latest.safetensors`.

| Variant | Maximum cross-document logit change | Validation cross-entropy |
|---|---:|---:|
| Original full-size model | 0.93667221 | 5.600837 |
| Isolated documents | 0.00000781 | 5.602146 |
| Isolated plus final full attention in each pass | 0.00000787 | 5.602742 |

These figures measure sensitivity to the boundary and an immediate change in loss with frozen weights. Both modified variants slightly increased loss here. We selected the isolated model for the reduction in cross-document dependence. The optional `hybrid` variant leaves all completed, same-document blocks visible to the final attention layer, retaining the learned bias. It showed no clear benefit in this test. An 8,192-token window requires new training and a change to the dense mask implementation to keep memory manageable.

## Two runs after 500 updates

We also trained each version from scratch for 500 updates with seed 42 and the same data order. Each model saw 2,048,000 prediction targets. The isolated run also excluded the tied embeddings from weight decay, so this comparison cannot tell us which change affected the loss.

| Held-out measure | Original | Isolated |
|---|---:|---:|
| Cross-entropy | 5.600837 | 5.590271 |
| Perplexity | 270.65 | 267.81 |
| Gutenberg perplexity | 385.85 | 384.16 |
| Simple English Wikipedia perplexity | 241.93 | 239.44 |
| English Wikipedia perplexity | 357.52 | 352.80 |
| Assistant perplexity on the first 256 validation chats | 416.37 | 415.92 |

Overall perplexity fell by about 1%. Both models scored 4 out of 16 at every retrieval distance, the result expected by chance. Neither had seen instruction tuning. These early measurements tell us little about the quality of the final chat model.

## Instruction tuning and evaluation

[Alloy's instruction stage](https://huggingface.co/Lantern-Field/Alloy-161M-Preview) mixes 44M supervised targets and 20M natural-text targets. Our `--replay` schedule trains for one pass over 208,473 chats (49,011,600 assistant and EOS targets). Every five chat updates a separate pretraining batch contributes 4,096 natural-text targets. The full schedule has 26,060 chat updates and 5,212 replay updates, totalling 21,348,352 replay targets. Replay supplies 30.3% of target positions. Each update averages its own loss, so this fraction is different from the fraction of optimizer steps. The goal is to reduce forgetting. Check both text and assistant perplexity for evidence of the trade-off.

The [Alloy distance sweep](https://huggingface.co/Lantern-Field/Alloy-161M-Base-Preview/blob/main/EVALUATIONS.md) inspired a small local diagnostic. We give a named person a coat of one of four colours, insert 0, 64, 192 or 384 intervening London BPE tokens, and score the four possible one-token continuations. Each gap has 16 balanced cases and chance accuracy is 25%. These template-based scores can expose retrieval problems. They are specific to our prompts and tokenizer. They are unsuitable for comparisons with published Alloy or SmolLM benchmarks.
