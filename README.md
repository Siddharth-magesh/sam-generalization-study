# SAM Generalization Study

We replicate and extend [Sharpness-Aware Minimization (SAM)](https://openreview.net/forum?id=6Tm1mposlrM) for a USC CSCI 567 research project. The main study asks whether retaining the chain-rule correction through SAM's normalized perturbation changes generalization, and whether a different perturbation radius helps. The original Google Research JAX implementation is the shared model and training reference.

**Team:** Siddharth Magesh, Jairo Céspedes, Mohammad Shaban, and Jiarui Bie.

**Final course report:** [PDF](docs/paper/report.pdf) · [LaTeX source and figures](docs/paper/)

## Completed experiments

| Study | Protocol | Result |
| --- | --- | --- |
| [SAM vs. SGD replication](results/js2_50epoch_summary/README.md) | CIFAR-10, WRN-28-10, 50 epochs, seed 0, full training split | Final test error was 3.76% for SAM and 4.37% for SGD. The shortened run reproduced the direction of the original comparison. |
| [Two-epoch radius calibration](results/hypothesis_chain_rule_radius_2epoch/sam_results_analysis.pdf) | Six pilot runs and twelve paired confirmation runs | Validation selected ρ = 0.01 for both methods. The mean recovery contrast was −1.31 percentage points (95% CI [−12.66, +10.04]). |
| [50-epoch CR-SAM radius sweep](results/hypothesis_chain_rule_radius_50epoch/sam_chain_rule_radius_50epoch_study.pdf) | Seed 0; SAM at ρ = 0.05 and CR-SAM at 0.05, 0.025, and 0.01 | Validation selected CR-SAM at ρ = 0.05. Final test errors at that radius were 4.42% for CR-SAM and 4.25% for SAM. |
| [50-epoch paired seed study](results/hypothesis_chain_rule_radius_50epoch_paired/sam_chain_rule_radius_50epoch_paired_study.pdf) | SAM and CR-SAM at ρ = 0.05 for seeds 1, 2, and 3 | The CR-SAM minus SAM test-error gap averaged **+0.02 points** (95% paired CI **[−0.63, +0.67]**). CR-SAM used **2.07×** the mean steady training time. |
| [SAM vs. input-gradient regularization](results/cifar100_resnet18_sam_igr_100epoch/README.md) | CIFAR-100, ResNet-18, 100 epochs, three paired seeds | Mean clean test accuracy was 77.07% for SAM and 76.43% for SGD. Validation selected a zero IGR penalty. |
| [Lower-penalty IGR follow-up](results/cifar100_resnet18_igr_lower_lambda/README.md) | Three fresh 100-epoch IGR runs at the validation-selected positive penalty, with reused SAM and SGD references | The selected penalty was 1e-5. Mean test accuracy was 76.65%. Measured input sensitivity fell, and the paired accuracy difference versus SGD remained uncertain. |

The two 50-epoch correction studies use a shared 45,000/5,000 train/validation split. The fixed-radius pairs measure repeatability at ρ = 0.05. The results leave open whether a matched radius sweep across multiple seeds would change the test-error gap. See the [paired seed differences](results/hypothesis_chain_rule_radius_50epoch_paired/tables/paired_seeds.csv), [paired statistics](results/hypothesis_chain_rule_radius_50epoch_paired/tables/paired_statistics.json), and [radius-sweep endpoints](results/hypothesis_chain_rule_radius_50epoch/tables/runs.csv).

Earlier [momentum SGD](results/momentum_sgd/final_epoch_summary.csv) and [Nesterov](results/nesterov_followup/final_epoch_summary.csv) pilot results, [executed reproduction notebooks](repro_notebooks/), and the separate [PyTorch validation track](https://github.com/Siddharth-magesh/sam-replication/tree/fast-pytorch-sam) document the preliminary work. The published comparisons above use JAX.

## Run the correction studies

Use Linux x86-64 with one visible NVIDIA GPU. The completed runs used an A100 40 GB. The setup script creates an isolated Python 3.8 and CUDA environment for the original JAX stack. To inspect the evidence, use the published reports and tables directly.

~~~bash
git clone https://github.com/Siddharth-magesh/sam-replication.git sam-generalization-study
cd sam-generalization-study
python3 scripts/setup_legacy.py

# One-epoch functional check on a reduced training subset.
bash scripts/run_hypothesis.sh smoke --epochs 1 \
  --output experimental_results/sam-smoke
~~~

Select the study you want to reproduce. Each command uses its corresponding config by default.

~~~bash
# Two-epoch validation calibration and paired confirmation.
bash scripts/run_hypothesis.sh all \
  --output experimental_results/radius-2epoch

# 50-epoch validation-only CR-SAM radius selection at seed 0.
bash scripts/run_hypothesis.sh focused \
  --output experimental_results/radius-50epoch-seed0

# Six fresh 50-epoch runs at rho = 0.05, paired by seed.
bash scripts/run_hypothesis.sh paired50 \
  --output experimental_results/paired-50epoch-seeds123
~~~

Run one study at a time. Keep the same configuration, source revision, environment, and output directory when resuming a run. The runner records a persistent study deadline and skips finished work. Use a fresh output directory when changing the protocol. The 50-epoch workflows evaluate the official test set after validation selection or the fixed-run checkpoint summaries are frozen.

The supervisor writes a report and a sibling `-report.zip` bundle. The default bundle excludes large checkpoints. Use `bash scripts/run_hypothesis.sh report --output PATH` to refresh a report, or `bash scripts/run_hypothesis.sh bundle --output PATH --include-checkpoints` for a full checkpoint backup. The [experiment guide](agent/instructions.md) covers the numerical settings, resumption, and timing definitions.

The released correction launcher works from the checkout shown above. To invoke the original trainer directly as `python -m sam.sam_jax.train`, clone into a directory named `sam` and run from its parent, following the upstream instructions.

## Repository map

| Path | Contents |
| --- | --- |
| [sam_jax/](sam_jax/) and [autoaugment/](autoaugment/) | Original implementation, models, and augmentation |
| [experiments/](experiments/) | Correction, replication, and input-gradient experiment runners |
| [results/](results/) | Published reports, tables, figures, and run provenance |
| [notebooks/](notebooks/) and [repro_notebooks/](repro_notebooks/) | Correction smoke notebook and earlier executed reproductions |
| [docs/](docs/README.md) | Result index, run guides, and historical notes |

Runtime environments, dataset caches, raw archives, and checkpoints are kept in ignored local paths. The curated result packages carry the study-specific settings and archived endpoint evidence.

## Attribution

This is a research fork of [google-research/sam](https://github.com/google-research/sam). Cite [Foret, Kleiner, Mobahi, and Neyshabur, ICLR 2021](https://openreview.net/forum?id=6Tm1mposlrM) for the original method. See [LICENSE](LICENSE) for Apache 2.0 terms and [OWNERS](OWNERS) for the project maintainers.
