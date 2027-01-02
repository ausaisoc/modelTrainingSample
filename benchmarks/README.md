# Training runs and evaluation

[V1 results](../README.md#v1-benchmarks) compare the 100M base and chat checkpoints with two 135M models on 15,428 questions. Each later run keeps its own results so that a checkpoint update changes just one file.

| Run | Code | Latest measurements |
|---|---|---|
| V1 quantisation | [Fit, run and score the mixed packs](../quantisation/) | [Accuracy and perplexity](../trainingNotes/quantisation.md) · [Results file](v1-quantisation.json) |
| V1.1 | [Scorer](../quantisation/zero_shot.py) | [January supervised run and paired scores](v1.1.md) |
| V1.5 | [350M Rust trainer](https://github.com/ausaisoc/modelTrainingSample/blob/port/rust-mlx-v1.5/rust-mlx/V15.md) | [V1.5 validation and chat](https://github.com/ausaisoc/modelTrainingSample/blob/port/rust-mlx-v1.5/benchmarks/v1.5.md) |
| V2 | [Low-rank adaptation pilot](https://github.com/ausaisoc/modelTrainingSample/blob/port/rust-mlx-v2/v2/README.md) | [V2 before and after adaptation](https://github.com/ausaisoc/modelTrainingSample/blob/port/rust-mlx-v2/benchmarks/v2.md) |
| V2.1 | [Scoring rules](../quantisation/zero_shot.py) | [Full supervised and DPO comparison with January V1.1](v2.1.md) · [INT4, KV, Zvec and Nanbeige](v2.1-inference.md) |

## Training status on 1 January 2027

At 09:24 AEDT the two active continuations were V1.5 mixed pretraining (47,320 of 122,071 updates logged, 47,300 saved) and V2.1 supervised training (67 of 147 updates, 81,876 conversations, five of eleven experts active). The V2 link above describes the completed dense pilot. The two active runs have different schedules and their update counts are not comparable.

## Update a report

From the root of the relevant branch, preview a summary with Python 3.12. The renderer reads a local JSON file and prints a table. Add `--write` to update just that run's Markdown file. It does not upload anything.

```sh
python benchmarks/render.py v1.5 outputs/summary.json
python benchmarks/render.py v2 outputs/benchmarks.json
python -m unittest discover -s benchmarks
```

For V1.5, an interim summary needs `step` and `validation_ce`. A final summary needs `base` and `chat` objects from the scorer. Each must include `text_ce`, `assistant_ce`, `sampled_targets_per_stream`, `assistant_tokens` and `conversations`. Optional `subsets` entries for `arc` and `piqa` each take a pair of numbers, correct answers followed by questions.

For V2, use `step`, `validation_targets`, `groups`, `before_ce` and `after_ce`. The last three arrays share the order general, domain, history, reference and technical. Keep the evaluation set and tokenizer fixed.

Commit only the rendered report on the matching branch. Keep input records, prompts, logs and weights outside Git. When comparing runs, check the task, split and scoring method first.
