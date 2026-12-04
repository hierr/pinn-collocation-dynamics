# Second peer-review submission

Read ignored `AGENTS.local.md`, if present.

## Scope

- This is the compact second PIML peer-review submission, based on research
  checkpoint `6a6a4fbb`. Match the first `peer-review` branch's review structure;
  the added contribution is PACMANN with adaptive diffusion.
- Keep the review self-contained. Preserve `src/`, standard post-processing,
  immutable `references/pacmann/burgers/`, reference datasets, and pinned
  dependencies from that research checkpoint. Obtain approval for numerical or
  dependency changes.
- Retain all 290 original final records, including the initial alpha-1 batch.
  Current comparison figures use 280 distinct trained models. The constant
  endpoint at nu = 0.1 reuses existing outcomes; no adaptive pi/100 batch exists.
- Preserve the two complete seed-4000 examples: ordinary PACMANN and refined
  adaptive diffusion at nu = 0.01/pi. Other large artifacts and full campaign
  execution code remain at the fixed research checkpoint.
- Use the existing Python 3.12 `venv`. Commands are in [README](README.md), and
  scientific reasoning and code navigation in [the guide](docs/peer_review.md).
- The optional demo is engineering validation. Select its method in
  `scripts/run_peer_review.py` and settings in `config/peer_review.yaml`.
  Outputs are disposable and ignored. Setup does not authorize scientific runs.
- Keep documentation concise, portable, and written for external reviewers.
  Explain adaptive-diffusion tuning, reused outcomes, and the exploratory use
  of already inspected evaluation seeds. Do not infer general superiority or
  comparable runtimes across different GPUs.
- Run relevant pytest checks with coverage, Ruff, and ty. Preserve safeguards
  for reference identity, numerical derivatives, matched populations, and fixed
  constraints. Avoid adding review-specific orchestration.

## Execution recovery

Retain planned seeds, numerical failures, and unfavorable outcomes. Never
silently replace or overwrite a run. Distinguish external interruptions from
scientific failures; saved weights do not support exact training resume.

## Change control

Obtain explicit approval for commits, tags, publication, numerical changes, and
additional scientific protocols. Use Conventional Commits. Preserve user work
and never store secrets in project files.
