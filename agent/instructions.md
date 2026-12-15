# SAM radius study guide

The published research code and result bundles are on `main`. The original
experiment revisions remain in the branch history and in the saved provenance.
Use the [main README](../README.md) for setup, experiment commands, and results.

## Study designs

| Workflow | Configuration | Training and selection |
| --- | --- | --- |
| `smoke` | `config.json` with explicit `--epochs 1` | Checks both directions on a small training and validation subset. |
| `all` | `config.json` | Two epochs per run. Seed 0 evaluates both methods at 0.01, 0.05, and 0.1. Selection uses final validation error, then validation loss, then smaller radius. Fresh seeds 1–3 compare the shared and selected radii. |
| `focused` | `focused50.json` | Seed 0, 50 epochs. SAM at 0.05 and CR-SAM at 0.05, 0.025, and 0.01. Freeze validation-only CR-SAM selection and train a same-radius SAM comparison if the selected radius differs from 0.05. |
| `paired50` | `focused50.json` | Six 50-epoch runs. Match SAM and CR-SAM at 0.05 for each of seeds 1, 2, and 3. Freeze the six training-summary hashes before test evaluation. |

Configurations live in [experiments/sam_hypothesis/](../experiments/sam_hypothesis/).
The 50-epoch paired interval uses seeds 1–3. The single-seed radius sweep is
separate. Read the individual reports for how outcomes are scoped.

## Numerical contract

- Use the authors' WRN-28-10, an effective batch of 256, eight logical batches of
  32, SGD with Nesterov momentum 0.9, learning rate 0.1 with cosine decay,
  L2 coefficient 0.0005 in each criterion evaluation, and global norm clipping
  at 5 after aggregation.
- The stratified CIFAR-10 split uses 45,000 training and 5,000 validation images,
  split seed 2026. Normalization uses training data. Matching a seed matches
  initialization, shuffling, augmentation, and per-step keys. Drop the training
  remainder and mask padded evaluation examples.
- Compute perturbations and optional corrections per logical batch. The passes
  share the incoming BatchNorm state and inputs. Retain the first-pass state.
  Compute the HVP at the original weights with its projected vector held constant.
  A zero base gradient gives a zero perturbation and correction.
- The 50-epoch schedule spans 8,750 updates. Full diagnostics run at epochs
  1, 10, 20, 30, 40, and 50. Relative L2 agreement with direct differentiation
  must be finite and at most 0.001; this is an implementation check.

## Environment and remote runs

Use [the legacy setup script](../scripts/setup_legacy.py) on Linux x86-64 with
one GPU visible. It installs the pinned Python 3.8.20, JAX 0.2.6, CUDA jaxlib
0.1.57+cuda110, Flax 0.2.2, TensorFlow 2.3.1, and NumPy 1.18.5 into an isolated
runtime. The original requirements stay in place. Use the smoke command before
starting an unfamiliar GPU configuration.

From the repository root, start a tmux session for the selected workflow. Use an
ignored output directory such as `experimental_results/paired-50epoch-seeds123`.
Detach with Ctrl-b then d; reattach with `tmux attach -t SESSION`. Reissue the
same command and output path to resume. Keep the original source, configuration,
dataset split, and environment fixed. A changed protocol needs its own output
directory. The 48-hour elapsed-wall deadline persists through resumes.

For the two 50-epoch studies the measured worker time was 14.52 hours for the
completed seed-0 sweep and 18.07 hours for the paired follow-up. These are
study-specific receipts. They can include worker startup, diagnostic evaluation,
restarts, and replayed work. The deadline tracks elapsed time separately.

## Evidence and recovery

The launcher records `protocol.json`, source and split snapshots, an event log,
run initialization hashes, checkpoint progress, epoch metrics, and diagnostics.
Validation summaries remain separate from final test records. Reported sharpness
is a common-radius lower bound and Lanczos produces approximate Ritz values.
The report bundle excludes checkpoints by default; the `bundle` command with
`--include-checkpoints` produces a full backup.

The focused run exposed an epoch-20 diagnostic OOM. Workers now checkpoint and
restart around diagnostic boundaries, using exit code 75 for planned restarts.
The reviewed repair receipt for the original focused run identifies the eligible
operational changes. Keep historical checkpoints bound to their saved protocol
and source rather than resuming them with newer training code.
