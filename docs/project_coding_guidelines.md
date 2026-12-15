# Project coding guidelines

`main` publishes the consolidated code and curated results. The historical research branches identify the recorded training source for earlier runs. Preserve their commits and experiment artifacts.

- Keep `sam_jax/`, `autoaugment/`, their license headers, and the upstream dependency pins intact. Put experimental changes in `experiments/` and launcher tooling in `scripts/`.
- Read the experiment's configuration and runner before editing training behavior. Keep comments focused and changes scoped to the experiment.
- Use Linux and the legacy environment for JAX reproduction. Changing dependencies, data ordering, numerical code, or a schedule changes the protocol. Start such a run in a fresh output directory.
- Keep checkpoints, datasets, credentials, and working logs under ignored local paths such as `experimental_results/`. Publish small result tables, figures, and sufficient provenance to identify the run.
- Report final endpoints and the selection policy. Keep incomplete, exploratory, and historical results labeled. Test data stays separate from validation-based selection.
- Preserve executed notebooks that serve as evidence. New checks can run locally without adding CI or standalone test files for routine publication work.
- Record substantial study changes in the existing project notes or agent tracker. Link current repository files by relative path and cite archived revisions where results depend on them.
