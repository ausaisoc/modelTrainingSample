# Expanded English training data

These datasets live alongside the original London experiment. Only processed files in the new directories should be used for the English expansion. The source archives are unfiltered. This is a general English corpus containing writing and events outside the nineteenth century.

## Prepared splits

| Material | Training | Validation |
|---|---:|---:|
| Gutenberg works | 1,359 | 17 |
| Simple English articles | 134,072 | 1,390 |
| Standard English articles | 233,075 | 2,318 |
| Total pretraining tokens | 347,159,367 | 3,937,170 |
| Smol-SmolTalk conversations | 207,986 | 11,126 |
| Local synthetic conversations | 487 | 50 |
| Total conversations | 208,473 | 11,176 |
| Supervised tokens per instruction pass | 49,011,600 | 2,574,056 |

The training set includes 1,345 new Gutenberg works alongside the 14 original books. Of the retained training chats, 19,775 contain multiple exchanges and 124,977 use only the complete exchanges that fit the context window. The chat mix favours short prompts. The Smol-Magpie-Ultra-Short subset supplies about 61% of training conversations. No changes were made to the old model or its original training files by these data builds.

## Sources

| Collection | Material used |
|---|---|
| [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Complete 1 November 2023 Simple English split and regular English shards 0 and 20 of 41. The ZIP contains 554,364 unfiltered article records. |
| [Project Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) | English shards 0 and 26 of 52 plus the original 14 training books. Raw files can include duplicate editions. |
| [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | All four train shards and the test shard. The upstream test set is used for validation, never for training. The previous local conversations are screened too. |
| [fastText language identification](https://fasttext.cc/docs/en/language-identification.html) | The 176-language detector screens prose and chat text. Detector weights are separate from the model. |

The [source manifest](../../../data/manifests/expanded_sources.json) pins revisions, file sizes and SHA-256 hashes. The Wikipedia archive retains IDs and URLs for attribution. Text was converted to JSON Lines and filtered for training. The Wikimedia dataset card lists CC BY-SA 3.0 and GFDL, the Smol-SmolTalk card lists Apache 2.0, and the Gutenberg catalogue includes works with differing rights. Retain provenance and check the relevant [Gutenberg terms](https://www.gutenberg.org/policy/license.html) and individual source licences before redistribution.

## Rebuild and validate

Run in the repository root with Python 3.12 and a C++ compiler. The original books and instruction files are already present in this workspace. On a fresh checkout also run the first two steps under “Original inputs” below.

```bash
EXP=experiments/london-1800-1875/looped_moe
source .venv/bin/activate
uv pip install -r "$EXP/requirements-data.txt"

# Original inputs on a fresh checkout
python scripts/fetch_gutenberg.py
python "$EXP/instruct.py"

# Expansion
python scripts/fetch_expansion.py
python "$EXP/sources.py"
RAYON_NUM_THREADS=5 python "$EXP/expand_books.py"
python "$EXP/expand_chat.py"
python "$EXP/audit_expansion.py"
python -m unittest discover -s "$EXP"
```

The downloader reuses verified files and retries interrupted transfers. The ZIP is generated locally at `data/raw/expanded/wikipedia-20231101.zip`. It includes the entire **Simple English** snapshot and a subset of standard English Wikipedia. No other Wikipedia language edition is used. Extracting the ZIP by hand is unnecessary.

### Pretraining

The script reads the ZIP directly and strips Wikipedia reference sections, very short articles, Gutenberg licence wrappers and common boilerplate. It screens text in paragraph-sized units of at most 900 characters. Only passages classified as English with a score of at least 0.80 are retained. A script filter rejects several non-Latin writing systems, at the cost of dropping some English discussions of mathematics, names and languages. Language detection is probabilistic. Isolated foreign words, quotations and proper names may remain.

Books and articles are deduplicated by normalised title and exact cleaned text. Related editions, paraphrases and quotations may overlap. The original two validation books are excluded by ID and additional title and text checks. New document titles are deterministically assigned to a roughly 1% validation split. These validation scores are not comparable to the prior two-book benchmark.

`data/processed/english_expanded/` contains little-endian uint16 token streams with end-of-document markers, a compressed document index with source URLs, split and token offsets, and checksums in metadata.json. The tokenizer stays the same as the London run, so older checkpoints remain compatible. Training shuffles full windows across the entire mix.

### Instruction tuning

The chat builder checks system, user and assistant messages separately and rejects likely translation tasks, fenced code, failed language checks and invalid turn sequences. An initial system instruction is folded into the first reader prompt. Oversize conversations keep the longest prefix of complete user and assistant pairs that fits 512 tokens. A first answer too long for the window is dropped with its prompt. The builder removes duplicate normalised first user prompts, reserving validation examples first. Each row records its source and upstream file and row number in the ID for Hugging Face examples.

`data/processed/instruct_expanded/` contains train.jsonl, val.jsonl and metadata.json. Each record includes messages, token length and number of supervised targets. The original 711-example set remains available separately. Assistant tokens and the end marker are the only supervised targets.

## Train and evaluate the English model

After building the datasets, run the full sequence from the repository root with the virtual environment active on macOS or Linux.

```bash
python -u experiments/london-1800-1875/looped_moe/english_run.py
```

The supervisor starts from random weights on a new run. It saves the first checkpoint at step 10, then restarts the pretraining worker every 250 steps to limit memory growth. The last step is 84,756. The supervisor checks the architecture, runs two epochs of assistant-only tuning and compares the completed models. Re-run the same command after interruption. A file lock prevents concurrent supervisors. A completed run exits immediately.

Follow the current stage in `outputs/english-chat/status.txt`. The base checkpoint is `outputs/english-100m/latest.pt`. The chat weights, report, scores and completion marker are in `outputs/english-chat/`. Use `python "$EXP/benchmark.py" --english` to repeat the comparison.

## Manual alternative

These are optional training commands. Use a separate run directory for each model. Build and audit the datasets first.

```bash
EXP=experiments/london-1800-1875/looped_moe
source .venv/bin/activate
python "$EXP/train.py" --data data/processed/english_expanded \
  --run outputs/english-100m --interval 500 --stop-after 100
python "$EXP/train.py" --data data/processed/english_expanded \
  --run outputs/english-100m --interval 500 --resume
python "$EXP/posttrain.py" --base outputs/english-100m/latest.pt \
  --data data/processed/instruct_expanded --run outputs/english-chat --interval 500
python "$EXP/chat.py" --checkpoint outputs/english-chat/chat.pt
```

The first command begins a fresh model and pauses after 100 updates. One sweep takes 84,756 updates at 4,096 tokens per update. Estimate remaining pretraining time from the elapsed seconds per update in a single worker. The timer restarts after each checkpoint reload. The examples save every 500 updates and on exit at the requested step to reduce disk writes. Use `--steps` on both pretraining commands to set a shorter schedule. To carry earlier learning forward instead, add `--init-from outputs/check-100m/latest.pt` **only on the first command**. This imports the older weights, including their exposure to the unfiltered London texts, and starts fresh AdamW state. For a run limited to the screened corpus use fresh weights. Resume checks the dataset, architecture and schedule before proceeding. The earlier overnight supervisor and benchmark are tied to the original experiment.

## Package a completed release

The [release utility](release.py) is specific to this English run and the Society's Hugging Face account. Run it locally with matching processed metadata. The SSH alias must point to a host with the experiment under `~/workspace/TimeCapsuleLLM`. The remote trainer needs no publishing credentials.

```bash
uv pip install -r "$EXP/requirements-release.txt"
python "$EXP/release.py" --host training-host
```

Replace `training-host` with the configured SSH alias. This checks the completion marker, downloads the checkpoints and results, verifies digests, tests both exports and prints the model card. The check exits before uploading by default. The temporary bundle is removed afterwards.

For the authorised release, add `--publish` and keep a single Hugging Face write token in the local ignored `.env`. The publisher verifies the account, stages the files privately, checks their hashes and makes the verified revision public. It refuses to replace a different release. The bundle contains base and instruct SafeTensors weights, a standalone PyTorch example, the tokenizer, source attribution, training settings and measured scores. It excludes optimiser state, raw conversations and credentials.
