# Running the V1.1 continuation

The worker already has a private installation in `completion-dec28`. The original launch agent, trainer, chat data, code and checkpoint paths belong to the reference run. Run worker commands from the V1.1 job root. The Python commands below use Python 3.11 with NumPy and tokenizers.

## Read the worker

```sh
tail -3 training.log
cat outputs/v11/status.txt completion-dec28/status.json
tail -10 completion-dec28/night.log
launchctl print "gui/$(id -u)/au.aisoc.escarpmentllm.v11.completion.dec28"
.venv/bin/python -B completion-dec28/night.py --verify
```

The agent runs every 120 seconds in the logged-in user's domain. A successful idle check exits immediately. At the end of step 81,494 it waits for the original pipeline to report tuning, scoring or completion. The tuner reuses the trainer's lock. The extension takes an independent lock, reads the committed base through one open file, checks the copy and never writes into the original output tree. The original tuning job may overlap the extension. Keep the user session logged in. The agent inhibits idle sleep while active.

The extension order is A1 from B0, F2 from A1, L3 from F2, R1 from B0, R2 from A1 and R3 from F2. R1, R2 and R3 are equal-budget controls. The first three checkpoints separate factual, fictional dialogue and fictional listening passages. Each child begins with fresh moments. Its own resumed checkpoint must match the full recipe. A child has a private invocation, metrics, checkpoint and verification record. The completion marker requires all six child hashes and a successful reload for each. It certifies execution only.

A failed invocation leaves diagnostics and retries on the next launch. To hold further stages, create `completion-dec28/hold`. The current stage can finish. After investigating, remove only that hold file to allow the next poll. Preserve failed receipts. Use a new directory for changed data or code. Do not register another agent against the same task. Once complete, the agent exits immediately on future launches. To retire it after completion, boot out the specific completion label and archive its plist outside LaunchAgents.

## Rebuild or test privately

In a clean V1.1 checkout, build the matching MLX static libraries first. The Metal library must be beside the binaries and test runner. Training data and model files stay outside source control.

```sh
python3 -B -m unittest discover -s training/v11
(
  cd rust-mlx
  cargo build --locked --offline --release --features v11
  cp ../.build/install/lib/mlx.metallib target/release/
  cp ../.build/install/lib/mlx.metallib target/release/deps/
  MLX_ENABLE_TF32=0 cargo test --locked --offline --release --features v11
)
```

For a fresh mirror, supply the original worker's V1.1 tokenizer, English and installed instruction directories, selected Australian JSONL at `au-next/mix.jsonl`, original checkpoint and the separate TimeCapsuleLLM processed collection. Set `SOURCE` to its processed directory. Use a new output path.

```sh
python3 -B training/v11/completion/stage.py private-rebuild "$SOURCE"
python3 -B private-rebuild/night.py --verify
private-rebuild/engine audit-chats --root private-rebuild/sft/general
```

The staging command neither trains nor registers an agent. Only the original worker installation uses `install.py`. The original training executable is pinned separately from the local inference candidate. Retain the original data manifests, credit registers, source terms and file hashes. The preparation scripts depend on the frozen V1.1 release and selected inputs. Unexpected source changes require a new audit.

## Automatic supervised queue

The supervised LaunchAgent is registered separately as `au.aisoc.escarpmentllm.v11.completion.dec28.post`. It checks every two minutes and runs at most one stage per invocation. Waiting polls exit successfully. Keep the worker user logged in. From the private worker root, inspect the queue with these commands.

```sh
cat completion-dec28/post-status.json
tail -15 completion-dec28/post.log
launchctl print "gui/$(id -u)/au.aisoc.escarpmentllm.v11.completion.dec28.post"
.venv/bin/python -B completion-dec28/post.py --verify
```

Both `outputs/v11/complete` and `completion-dec28/complete.json` must be present. The controller verifies that the original chat run finished step 34,725 using the base copied as B0, that the original base and chat scores cover the expected targets, and that the continuation receipts form the expected chain. It checks the pinned scripts, engine, inputs and schedule before launching each stage. All stages use seed 42 and the shared experiment lock.

The supervised plan in `completion-dec28/post-plan.json` contains 252,408 updates. Training proceeds in this order.

| Order | Checkpoints | Work |
|---|---|---|
| 1 | SA | General tuning from A1 |
| 2–3 | SF2, D11 | General tuning from F2, then voice and dialogue replies |
| 4–5 | SL3, E11 | General tuning from L3, then listening replies |
| 6–9 | D10, E10, SR, SQ | Ordinary substitutions and general controls |
| 10–12 | SR2, D00, D01 | Dialogue comparison without fictional passage training |
| 13–15 | SR3, E00, E01 | Listening comparison without the listening passage stage |

Each stage keeps its own chat checkpoint and verification receipt. Full development scoring and separate voice, dialogue and listening validation must succeed before the controller writes `runs/<stage>/post-done.json`. These scores measure prediction loss. Behavioural and cultural reviews remain separate. `post-complete.json` records all fifteen checkpoints after final verification. The queue does not publish or promote a model.

A failed training job retries from its most recent committed checkpoint. A verified model with incomplete scoring resumes at the missing report. If an input or parent changed, preserve the diagnostic log and restore the pinned version. To hold only this queue between stages, create `completion-dec28/post.hold`. Remove that file to continue. A running stage finishes first. The common `completion-dec28/hold` pauses both controllers between stages. The installation command `.venv/bin/python -B completion-dec28/install.py --post` is idempotent for the existing registration. Avoid launching the same stages manually while the queue is active.

## Run later studies

After reference scoring and the extension complete, run `.venv/bin/python -B completion-dec28/experiment.py reference` to obtain development scores. The automated queue manages supervised children. The parent list in `experiment.py` is authoritative. The E comparison tests listening on a voice-pretrained parent with the same general SFT. E1 adds listening replies, E0 gives ordinary substitutions. These are separate experiments. The runner does not merge all fictional examples into default chat.

The `screen` study runs 2,000 base steps per cell with the full schedule. The `architecture` study resumes the selected seed through base, A1 and SA. Use paired seeds 42, 43 and 44. Run one study at a time. Allow additional storage for replicated training. Compare development reports only at equal stages. No automatic promotion is implemented.

`evaluate.py` takes a model, the source data directory and a fresh private report directory. It scores dialogue contrasts and leaves attribution, cultural scope, factuality and voice review pending. Use `--limit 1` for a smoke test. The private outputs can contain generated text. Do not publish them.

`bench.py` accepts the candidate engine path, an isolated base checkpoint and a fresh output file. The candidate offers fixed context, adaptive context and completed-block reuse. The two faster paths are experimental. Run the real checkpoint test with `V11_TEST_CHECKPOINT` set to an absolute path and `MLX_ENABLE_TF32=0` in the Rust test command. A failed tolerance check blocks exact-path promotion. The original overnight engine does not contain the experimental cache.

## Direct preference optimisation

The optional private DPO stage starts after all 15 supervised receipts. The frozen reference is SA, the verified general Australian SFT checkpoint. DPO never changes SA, the existing queue, the default chat launcher or the selected weights. The child occupies a separate `runs/DPO-SA` directory.

Build the V1.1 release binary as above. On a worker with the original data, pretraining receipts and verified SA, put this binary at `completion-dec28/dpo-engine` alongside the existing Metal library and put `dpo.py`, `dpo_pairs.py` and the updated installer in that directory. Leave `engine` and the pinned supervised scripts unchanged. On the original worker the new installer is named `install_dpo.py` to preserve the previous one. The following commands register and inspect the separate job.

```sh
.venv/bin/python -B completion-dec28/install_dpo.py --dpo
.venv/bin/python -B completion-dec28/dpo.py --verify
cat completion-dec28/dpo-status.json
tail -10 completion-dec28/dpo.log
launchctl print "gui/$(id -u)/au.aisoc.escarpmentllm.v11.completion.dec28.dpo"
```

The job checks every two minutes, observes the existing holds and `completion-dec28/dpo.hold`, and takes the shared experiment lock only after supervised completion. It resumes from an atomic optimizer checkpoint every 50 updates or at the final step. A completed preference report allows a scoring retry without another training pass. For an error, inspect the log and verify the exact parent, data, code and engine hashes before resuming. Keep a new experiment separate if any of those inputs change.

The private pair builder takes structured Australian facts with a single matching field in the source passage and a matching training prompt and answer. It rejects repeated prompts across the training and validation files. It swaps answers reciprocally within topic and split across distinct source groups. These are synthetic comparisons. Development prompts are separate from DPO training but the original supervised run has seen the preferred replies. Keep independent factual testing separate. No cultural or fictional voice preferences are inferred.

Use `dpo-engine dpo --parent PATH --pairs FILE --run NEW_DIR --check` to validate a supervised parent and paired JSONL offline. Each row has string fields `id`, `group`, `split` (train or dev), `prompt`, `chosen` and `rejected`. The registered pilot additionally pins the full generated file, including topic, locator and donor provenance. The engine accepts a single reader turn and one target response per choice. Training uses the full FP32 model, a fresh optimiser, one epoch, seed 42, batches of eight pairs, beta 0.1 and a peak learning rate of 0.000001. The graph sums response log probabilities through EOS and excludes the prompt and padding. Only the policy receives gradients.

The completion receipt covers the preference diagnostics, full development scores and separate voice, dialogue and listening scores. Check raw answers against the original model before any selection decision. To retire the poller after completion, unload its specific launchd label and archive its plist.

### Expanded preference comparison

The expansion is an independent SA child. After the first DPO run has finished, the additional worker verifies that run's completion receipt and all five reports, then uses the unchanged SA weights as both the initial policy and the reference. The original jobs and the first pilot remain reproducible. The extra runtime includes 515 optimisation steps and scoring.

Deploy `expanded.py`, `dpo_expand.py`, `preference_report.py` and the new installer (under the name `install_expanded.py`) alongside the pilot. Keep the exact private `expanded-review.jsonl` from this experiment. It contains the 24 assistant-reviewed SA failures, their replacements and review reasons. The worker verifies its digest and rebuilds the remaining rows from the pilot, Australian source files, training and validation splits, and the scenario definitions. Preserve the private inputs outside Git.

```sh
.venv/bin/python -B completion-dec28/install_expanded.py --expanded
.venv/bin/python -B completion-dec28/expanded.py --verify
cat completion-dec28/expanded-status.json
tail -10 completion-dec28/expanded.log
```

The LaunchAgent checks every two minutes in the logged-in server account. It honours the previous holds and `completion-dec28/expanded.hold`. The same experiment lock serialises the runs. The DPO executable can resume against the identical recipe. Completion requires the local preference report, cross-model comparison, full development score, and voice, dialogue and listening evaluations. Check `runs/DPO-expanded/comparison.json` for matched preference results and `expanded-complete.json` for the six report hashes. No job changes the default model.

The new prompts cover competing details, changing plans, missing information, requests, rewrites and repeated fragments. Diagnostic templates and training templates are separate. Source groups and locators remain in a single split. Use the independent fact and open-ended evaluations as additional checks, since many diagnostic facts were already in supervised training. Repetition tests include cases where the preferred answer is as long as or longer than the rejected answer. Report those separately to expose any preference for short replies.
