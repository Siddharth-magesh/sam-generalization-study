# Project documentation

The [project README](../README.md) lists the completed studies, headline results, and supported launch commands. Each result package identifies its own model, data split, horizon, and comparison.

## Experiment guides

- [SAM and CR-SAM](../agent/instructions.md)
- [50-epoch CIFAR-10 SAM vs. SGD](../experiments/cifar10_wrn28x10_sam_sgd_50epochs_seed0/instructions.md)
- [100-epoch CIFAR-100 SAM and input-gradient regularization](../experiments/cifar100_resnet18_sam_igr_full/instructions.md)
- [Exploratory lower-lambda IGR follow-up](../experiments/cifar100_resnet18_igr_lower_lambda/instructions.md)

## Archived records

- [Original JAX replication analysis](results/js2_50epoch_results_analysis.md)
- [A100 one-epoch timing experiment](../experiments/cifar100_resnet18_a100_one_epoch_timing/instructions.md)
- [Jetstream operations and debugging log](../experiments/cifar10_wrn28x10_sam_sgd_50epochs_seed0/jetstream_runbook.md)
- [Colab model-initialization diagnostic](archive/colab_a100_model_init_diagnostic.md)
- [Project tracking](project_tracking.md) and [technical notes](notes.md)

The historical runbooks record the machine paths and revisions in use at the time. Use the [current coding guidelines](project_coding_guidelines.md) for changes to this checkout.
