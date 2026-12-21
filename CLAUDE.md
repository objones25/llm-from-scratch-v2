# llm-from-scratch-v2

Retrains the 479M model from objones25/llm-from-scratch with the same
architecture and compute but packed data, then compares old and new on a
GitHub Pages dashboard.
Design: docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md

## Load these skills before the work, not after
- Any Python: objones-core:negative-space-programming
- Tests: objones-core:pytest-expert
- Model or sizing: objones-ml:transformer-architecture
- Training code: objones-ml:pytorch
- Logging or W&B: objones-core:observability-expert
- Shell scripts: objones-core:bash-scripting-specialist

## Rules
- Write all code from scratch. The old repo is a reference to test against,
  not a source to copy.
- Do not change anything in the design's "Held fixed" column.
- Only Owen launches paid pods. Give the command, hours and maximum cost.
- Every number on the dashboard names its run id or script.

## Done means
Tests, linter, type checker, test audit and negative-space audit all pass.
