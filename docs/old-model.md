# The old model's files

Recovered on 2026-12-21 from the RunPod network volume `llm-inference-checkpoint`, folder `dpo-checkpoints/`. Everything below was read from the files, with `torch.load(..., weights_only=True)` on torch 2.16.0.

| File | Bytes | SHA-256 |
|---|---|---|
| `step_176.pt` | 1,914,278,811 | `76978eb5f002fc5b56f9c8ad1e70b90496c855d06afa34fe7727edc577d93c68` |
| `tokenizer.json` | 2,324,330 | `892393ac84deb515ddbd057590a04a8fe70f724319109084a59e6dda83be5e5c` |

`artifacts/tokenizer.json` is an identical copy of the tokenizer. The checkpoint is not in this repository.

## Checkpoint

- Top-level keys: `model_state`, `optimizer_state`, `step`, `dataset_state`, `model_config`.
- Saved step: 176. The folder name says this is the DPO stage, so it is not a pretraining step.
- `optimizer_state` has no per-parameter state, and `dataset_state` is `None`. The file holds weights only.
- Saved config: `vocab_size=32768, d_model=1440, n_layers=20, n_heads=20, n_kv_heads=4, dropout=0.0, rope_theta=10000.0`. It has no `d_ff`; the MLP weights are 3840 wide.
- `model_state` has 163 tensors, all `float32` and all finite.
- `head.weight` equals `token_emb.weight` exactly, and both use the same storage. Counted once, there are 478,553,760 parameters.

| Tensor | Shape |
|---|---|
| `token_emb.weight`, `head.weight` | 32768 x 1440 |
| `blocks.N.ln1.weight`, `blocks.N.ln2.weight` | 1440 |
| `blocks.N.attn.q_proj.weight`, `blocks.N.attn.out_proj.weight` | 1440 x 1440 |
| `blocks.N.attn.kv_proj.weight` (keys and values in one matrix) | 576 x 1440 |
| `blocks.N.mlp.w_gate.weight`, `blocks.N.mlp.w_up.weight` | 3840 x 1440 |
| `blocks.N.mlp.w_down.weight` | 1440 x 3840 |
| `ln_f.weight` | 1440 |

## Tokenizer

Byte-level BPE with 32,768 distinct ids (0 to 32767) and 32,510 merges. `[UNK]` is 0 and `[PAD]` is 1; both are special tokens. It has no normalizer, post-processor, truncation or padding setting.

## Fill of the old rows, measured with the recovered tokenizer

Measured on 2026-12-21 by `scripts/measure_fill.py` on 2,000 FineWeb-Edu documents: positions 1,000 to 2,999 of the old run's stream (`shuffle(seed=42, buffer_size=1000)`, datasets 5.0.1, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`), saved by `scripts/make_validation_ids.py --fill-sample`. None is one of the 1,000 validation documents. The old run gave each document its own 2,048-token row and cut longer ones, so a row's fill is `min(tokens, 2048) / 2048`.

| Measure | Recovered tokenizer | Earlier audit figure |
|---|---|---|
| Mean fill | 39.05% (standard error 0.63 points) | 38.6% (0.6 points) |
| Documents over 2,048 tokens | 8.95% | 8.5% |
| Tokens lost to cutting | 20.7% | 23% |

The sample has 2,017,086 tokens (1,009 per document). The earlier figures used a tokenizer trained the same way as the old one, not the old file. Mean fill differs from the earlier figure by 0.45 points, under one standard error; the share over 2,048 tokens is 0.45 points higher and the share of tokens lost 2.3 points lower. `artifacts/padding_example.json` holds 64 rows laid out the old way and 64 packed, as segment lengths.

The old stream is not one file at a time: datasets 5.0.1 deals the shuffled file list into 10 groups of 14 files and reads the groups round-robin before the 1,000-document buffer, so the validation documents come from the first rows of 10 different files. `artifacts/validation_ids.json` records the groups, the file order and each document's file.

### Overlap between the old run's data and the new run's

The old run read from the start of the first file of each of the 10 groups (by the estimate below it did not reach a second file). `prepare pretrain` reads whole files in this order: the first file of every group in group order, then the second file of every group, and so on. Its first 10 files are therefore exactly the 10 files the old run read, and, on that estimate, every document the old run trained on is in the new run's data, apart from the 1,000 validation documents, which are excluded from both.

Estimates, not measurements:

- The old run used 18,500 x 256 = 4,736,000 documents, one per row, so about 474,000 from each of the 10 files, about two thirds of each file if a file holds about 700,000 documents (100B tokens over 140 files, at 1,009 tokens per document in the fill sample).
- The new run needs 9.7B tokens, about 13.6 files at about 0.71B tokens each: the 10 files the old run read, then about 4 second files. About 73% of its tokens would come from files the old run also read, including all the documents the old run saw.
- The new run is not fresh data. It sees every old document again, plus the unread third of those 10 files and about 4 more files. The page and write-up should say so.
