# Same model, same compute, packed data: design

Date: 2026-12-21. Status: reviewed once, waiting for Owen's approval.

## Intent

Retrain the 479M-parameter model from [llm-from-scratch](https://github.com/objones25/llm-from-scratch) with the same architecture and compute, and fix how the data reaches it. Then show old and new side by side on a public page.

It is a portfolio piece. It should show two things: finding out why the first model was weak, and running a training job with careful engineering.

## What the audit found

Measured on 2026-12-21 against commit `b991e01`.

| Finding | Evidence |
|---|---|
| About 61% of pretraining positions were padding | Each document got its own 2,048-token row. On 2,000 held-out FineWeb-Edu documents the mean fill was 38.6% (standard error 0.6 points) |
| Long documents were cut off | 8.5% of documents exceed 2,048 tokens; cutting them dropped 23% of all tokens |
| The model saw about 3.7B real tokens, not 9.7B | 18,500 steps x 256 rows x 2,048 positions x 0.386. That is 8.7 tokens per non-embedding parameter, not 22.5 |
| "Capacity-limited" was not shown | It rested on validation loss flattening in the last 500 steps, where the cosine schedule averages 10% of peak learning rate |
| SFT was mostly repetition and padding | 12,000 steps at the default batch is 2.9 passes over SmolTalk, in rows 43% full: 65% as many positions as pretraining |
| The model code was correct | Logits equal Hugging Face Llama's on copied weights (difference 0.0); cached decoding matches the full forward to 7e-7 |

The fill was measured with a tokenizer trained the same way as the old one, not the old file itself. Repeat it with the old `tokenizer.json` once recovered.

## Goals

1. Pretrain on 9.70B packed tokens, the same 18,500 steps x 524,288 positions as before.
2. SFT for one packed pass over SmolTalk (about 1.03B tokens, about 1,960 steps).
3. Compare old and new under identical evaluation code, and publish the result whichever way it goes.
4. Resume after any crash with no lost or repeated data and no hand-typed path.
5. Total RunPod spend at or below $250, enforced outside the training process.
6. A static GitHub Pages dashboard in the style of [drbm25](https://objones25.github.io/drbm25/).

## Not in scope

- A larger model, new architecture features (QK-norm, Muon, MoE) or a new schedule. Each would add a second explanation for any improvement.
- DPO, RLAIF, GRPO, a serving endpoint, multi-GPU training.
- Distillation. It is a possible second experiment. Because this run keeps the old tokenizer, it would train on text a 1.5B to 3B teacher writes, not on the teacher's logits, which need a shared vocabulary.

## What would make this a failure even if it runs

- A comparison with a confound that the page does not state.
- A number on the page that nobody can trace to a run or a script.
- A bill the cap should have prevented.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. Same 479M model, packed data | Direct before/after; less headline scale | Chosen by Owen |
| B. 750M model, packed data | About 222 h, $487; size and data effects cannot be separated | Rejected for now |
| C. Small-scale GRPO | Needs someone else's base model; drbm25 already shows RL | Rejected |

Owen also decided: all code written from scratch in a new public repo; only Owen launches paid pods; both models' weights go on Hugging Face.

## Controlled comparison

| Held fixed | Changed |
|---|---|
| Architecture: d_model 1440, 20 layers, 20 heads, 4 KV heads, d_ff 3840, vocab 32,768, tied embeddings, RoPE base 10,000 | Documents are packed end to end, with an end token between them |
| Tokenizer file and chat format | No truncation |
| AdamW (0.9, 0.95), weight decay 0.1 on 2-D weights, clip 1.0 | Loss is averaged over all real tokens in a step |
| Peak LR 3e-4, floor 3e-5, 200 warmup steps, cosine over 18,500 steps | Windows are shuffled globally, not in a 1,000-document buffer |
| Batch 32 x 8 accumulation x 2,048 positions, bf16 | SFT is one packed pass, not 2.9 padded ones |
| Source: FineWeb-Edu `sample-100BT`; same 1,000 validation documents | |

**Packing rules.**

- Attention stays plain causal and may cross document boundaries. Masking per document would change the attention code and its speed, and so the comparison.
- `[PAD]` stays the end token: the old SFT already used it as its stop signal, and adding a token would change the vocabulary.
- The end token is a training target in both stages. The old pretraining never trained on one, so this is part of the change being tested.
- Documents and conversations may cross window boundaries. In SFT only assistant turns and their end token are targets, as before.
- "Real-token share" counts everything except filler. End tokens are reported separately. Packed windows have no filler, so the 99% check catches a broken packer.

SFT keeps the learning rates in the old training guide (3e-5 to 3e-6). Warmup stays at the same 2.5% of the run: 300 of 12,000 steps before, 50 of about 1,960 now.

**Known asymmetry.** The only old checkpoint found is the final one, after SFT and one DPO epoch. The new model has no DPO. The old write-up calls that DPO signal weak, and the page must say this.

### What gets measured

| Comparison | Old | New |
|---|---|---|
| Base model, old protocol: one document per row, cut at 2,048, mean of 31 batch means over 992 documents (the old loader dropped the last 8 of 1,000) | Final `val_loss` from the old W&B run | Computed by a reimplementation of that protocol |
| Chat model: loss on SmolTalk test conversations | Old checkpoint | New SFT checkpoint |
| Chat model: HellaSwag, ARC-Easy and PIQA, scored by answer log-likelihood, with 95% bootstrap intervals | Same code | Same code |
| Chat model: 200 fixed prompts, greedy | Saved outputs | Saved outputs |

**Validation documents.** The old code took the first 1,000 of a seed-42 shuffled stream and saved no list. Rebuild it once with `datasets` 5.0.1, the version in the old `uv.lock`, commit the document ids, and exclude those ids and any identical text from training. The dataset was last changed on 2025-07-11, before the old run, so the order should match. Pin revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` for all data.

**Checking the old protocol.** The old pretrained-only checkpoint is gone, so the old number cannot be recomputed. Instead, run the old repo's own `evaluate` and the new version on the surviving old checkpoint. They must agree before the base-model row is used.

**Benchmarks.** Full standard evaluation splits, raw text without the chat template, answer log-likelihood divided by answer token count. Chance level is shown beside every score, and a result whose interval includes chance is labelled that way.

The prompts are chosen and committed before the new model is trained. They include the two from the old README.

## Components

Each module does one job and is testable without a GPU.

| Module | Job | What must never happen (checked at runtime) |
|---|---|---|
| `model` | Transformer, RoPE, grouped-query attention, SwiGLU, KV cache | Head and KV counts that do not divide; a multi-token query against a non-empty cache; cache overflow |
| `convert` | Load the old checkpoint into the new model | An unmapped or left-over tensor; any shape change; tied embedding and output weights that differ (stop and inspect) |
| `prepare` | Tokenize to `uint16` shards plus a manifest with counts and SHA-256 hashes | A token id at or above the vocabulary size; a validation document in training; too few tokens for the run |
| `batches` | Map a step number to its batch through a seeded permutation of windows | A window used twice in a pass; an index out of range; a manifest that differs from the checkpoint's |
| `train` | One loop for both stages | A non-finite loss or gradient reaching the optimizer; a step with no supervised tokens; pretraining real-token share below 99% |
| `checkpoint` | Write, verify and find checkpoints | A partial file under a final name; resuming with a different config or dataset; starting fresh when checkpoints exist but none verify |
| `metrics` | Compute health metrics on a fixed probe batch | Probing that changes gradients, RNG state or train mode |
| `evaluate` | Every comparison above | Old and new scored by different code paths |
| `launch.sh` | Volume, pod, budget, status, stop | A pod without an auto-terminate time; a launch that could exceed the cap; deleting a volume without a typed confirmation |
| `site/` | Static dashboard reading exported JSON | A number without a source run id |

Because the batch is a pure function of the step, resume needs no stream state. This replaces the old streaming loader, which dropped its shuffle buffer on resume.

### Checkpoints

Each stage keeps two files: `latest` (every 100 steps, about 29 minutes) and `best` (lowest validation loss, checked every 500 steps). Each holds weights, optimizer, step, RNG state, config, dataset hash, W&B run id and best loss, at about 5.7 GB.

Writes go to a temporary file, are flushed, hashed and renamed. Resume takes the newest file whose hash verifies, and logs an error naming any that failed.

### Storage

A 60 GB network volume, about $5.40 a month at $0.09/GB. It holds about 19.4 GB of pretraining shards, 3 GB of SFT shards, two checkpoints per stage (23 GB) and one temporary file (5.7 GB).

## Observability

W&B takes numbers. Standard `logging` takes events, as JSON lines on the volume. The W&B run id is saved in the checkpoint, so a resumed run continues the same charts.

| When | Metrics |
|---|---|
| Every step (about 17 s) | loss, LR, gradient norm before clipping, tokens/s, step time, data wait, real-token share, peak GPU memory, estimated spend |
| Every 100 steps | per block: gradient norm, update-to-weight ratio, residual-stream norm, input/output cosine, share of inactive MLP gates, largest attention logit, mean attention entropy, mean output norm of the q, k, v, attention-output and MLP down projections; plus final-norm output size |
| Every 500 steps | packed validation loss, old-protocol validation loss, greedy answers to 8 fixed prompts |

The run alerts and stops on a non-finite loss or gradient. It alerts and keeps going if throughput falls below 70% of the smoke-run value, or if an attention logit passes 1,000.

The saved answers feed a slider on the page that shows the model learning.

## Launching

`launch.sh` runs on macOS's bash 3.2 and has a `--dry-run` that prints every action and the maximum cost.

| Command | Does | Machine |
|---|---|---|
| `prepare` | Creates the volume if missing, builds shards | CPU pod |
| `smoke` | 200 steps; kills the process midway and resumes; reports throughput and projected cost | A100 |
| `pretrain` | Starts or resumes; same command both times | A100 |
| `sft` | Starts or resumes from the pretrained weights | A100 |
| `status`, `stop` | State, spend and last metrics; checkpoint, then terminate | none |

Amendment, 2026-12-22: no A100 was free in the data centers with network volumes, so the launcher also accepts an H100 SXM (`PACKEDLM_GPU=h100`, $4.39/h). The training is unchanged (same model, data, batches, steps and schedule in bf16); speed, price and small run-to-run numeric differences are not. The run's GPU is recorded with the smoke result, and the dashboard must state it next to the old run's A100.

- **Confirmation.** Every paid command prints its maximum cost and needs a typed confirmation at a terminal, so an agent cannot launch it.
- **Spending cap.** Before each launch the script reads past spend for this project's pods from RunPod billing and refuses if it cannot. It then sets the pod's auto-terminate time from the money left.
- **Finishing.** The pod deletes itself when a stage completes.
- **Crashes.** A supervisor in the pod restarts training from `latest` at most 3 times, then deletes the pod. If the pod itself disappears, rerunning the same command resumes.
- **Reproducibility.** The pod checks out an exact commit and installs from `uv.lock`. The image is pinned by digest.
- **Secrets.** The W&B and Hugging Face tokens are RunPod secrets, referenced by name.

### Cost

| Stage | A100 hours | At $2.19/h |
|---|---|---|
| Pretraining | 87.9 | $193 |
| SFT | 9.3 | $20 |
| Left under the cap for smoke tests, CPU time, evaluation, storage and restarts | | $37 |

Hours assume the old run's measured 79.3 TFLOP/s, counting 6 FLOPs per non-embedding parameter per token. The price is RunPod's Secure Cloud A100 SXM rate on 2026-12-21. Network volumes require Secure Cloud.

The smoke run replaces this estimate with a measurement. Owen sees the new projection before launching pretraining. If the whole project is projected above $235, stop and decide together, because that leaves too little for restarts and the schedule length cannot change midway. A crash loses at most 100 steps, about $1.

## Testing

Tests are written first and run on CPU with tiny inputs. The rules are the pytest-expert gates: no test over 2 seconds, no network, and a mutation check on each core function.

| Area | Key tests |
|---|---|
| Model | Equal to Hugging Face Llama on copied weights; cached decoding equals full forward; no position sees the future; one batch can be memorized |
| Packing | Property tests: every token appears once and in order; end tokens fall between documents; targets are inputs shifted by one |
| Batches | Property tests: no repeats in a pass; the same step always gives the same batch |
| Resume | N steps straight equals k steps, stop, resume, N-k steps, bit for bit on CPU |
| Checkpoints | Truncated file, flipped byte, wrong config, wrong dataset, crash between write and rename |
| Loss | Accumulated micro-batches equal one large batch, with uneven supervised counts |
| Launch script | bats against a fake `runpodctl`: cap reached, billing unreadable, existing volume, resume, spaces in paths |

CI runs lint, types, tests and the test audit on every pull request.

## Dashboard

One static page, built from committed JSON.

1. Side by side: pick a prompt, see both models' answers.
2. Where the compute went: real training rows drawn old way and new way, padding visible.
3. Watching it learn: a step slider over the 8 fixed prompts, tied to the loss curve.
4. Scores with intervals, including any the old model wins.
5. Training health: per-block metrics over time.
6. What it cost, what broke, and the known asymmetry.

## Milestones

Each ends in something checkable. Steps marked $ need Owen to launch them.

1. Recover the old checkpoint and tokenizer from the 10 GB volume `llm-inference-checkpoint`; back them up to Hugging Face. ($, small)
2. Model, conversion and evaluation code; score the old model.
3. Data preparation, batches, training loop, checkpoints and metrics, passing on CPU.
4. Launch script; `prepare`, then `smoke`. ($)
5. Pretrain. ($)
6. SFT and all comparisons. ($)
7. Dashboard and write-up.

## Risks

| Risk | Response |
|---|---|
| The old tokenizer is not on the volume | Ask Owen. Without it, losses are not comparable and only the benchmarks and prompts are |
| `runpodctl` 2.9.0 is installed, but volume commands need 3.1.0 or later | Update first, then recheck every flag against its help text |
| A100 stock was low to medium on 2026-12-21, and a volume ties pods to one data center | Choose the data center when creating the volume, by A100 availability. US-MD-1 had the most |
| The old W&B run is missing | The base-model row is dropped and the page says so |
| The new model is not better | Publish that, with the curves |

## Left to the builder

File layout inside `src/`, exact function signatures, shard size, the page's visual design, and which chunked cross-entropy to use, provided a test shows it equals `F.cross_entropy`.
