# PINN Collocation Dynamics — hyperparameter tuning

This persistent `hyperparameter-tuning` branch retains tuning code,
configurations, artifacts, and decisions. Dataset validation lives on
`dataset-validation`; accepted implementations and full frozen-setting
evaluations live on `main`. Transfer selected changes and conclusions between
branches, citing the source commit, rather than merging entire workstreams.

## Current development campaign

The [bounded alpha refinement](docs/research_context.md#bounded-alpha-refinement),
transferred from accepted main checkpoint `3966c3b`, completed all **96 new runs**:
72 six-seed screening extensions and 24 ten-seed finalist extensions. It selected
**alpha 0.5 at `nu = 0.01/pi` and alpha 20 at `nu = 0.01` and `0.001`** by mean
final solution relative L2. Base sigma and all other scientific controls remained
frozen; no new control runs were required. See the
[screening and finalist results](docs/results.md#bounded-alpha-refinement).

The initial development sweep completed all 60 planned runs: four finite alpha
values at five viscosities on paired seeds 3000–3002. Its
[protocol](docs/research_context.md#adaptive-diffusion-development) and
[results](docs/results.md#adaptive-diffusion-development) retain the original
constant-endpoint selection and numerical summaries. The subsequent ten-seed
`nu = 0.01/pi`, alpha 1 evaluation on `main` did not show an overall improvement,
motivating the present refinement. All earlier results remain retained.

The completed sigma sweeps and their artifacts remain on this branch; their
[results](docs/results.md) include the `nu = 0.001` selection of **sigma = 1e-6**.
Frozen evaluations and subsequent cross-regime analyses are maintained on `main`.

Tune separately at each selected viscosity, then assess frozen settings for
solution and independent PDE-residual error on paired evaluation seeds 4000–4009.
Those outcomes have already been inspected in the study; this follow-up does
not constitute untouched confirmation. The
[study decisions](docs/research_context.md#accepted-controls-and-evaluation-policy)
record the accepted controls; [results](docs/results.md) will consolidate outcomes.

## Setup and execution

Use Python 3.12 and the existing uv-managed local `venv`.
The locked stack includes DeepXDE 1.14.0 and PyTorch 2.7.1 with CUDA 12.8
wheels. The preceding sigma sweeps used Python 3.12.12 and an NVIDIA GeForce
RTX 5070 (12 GB, driver 617.42). Adaptive diffusion runs used Python 3.12.16
and an RTX 5090 (32 GB, driver 595.99.02), with up to 15 concurrent workers.
The [shared initial campaign protocol](output/burgers/nu_0p0031830989/alpha_0p1/README.md#execution-conditions)
records the first sweep's execution conditions and timing limitations.
Refinement used two RTX 5090 GPUs: one viscosity sweep on one GPU and two
concurrent sweeps sharing the other. Alpha batches were sequential within each
sweep. Screening used three or six concurrent seeds per batch; finalist
extensions used four. Workers retained the same single-thread limits.
The shared host and differing GPU concurrency prevent direct timing comparisons
with the earlier RTX 5070 evaluations.
The backend is PyTorch with float64; saved metadata records the training device,
source revision, dataset fingerprint, and dependency versions.

```bash
uv venv --python 3.12 venv
VIRTUAL_ENV="$PWD/venv" uv sync --active --locked
```

### Adaptive diffusion development

Select `NU_TAG`, `STAGE`, and `ACTION` in
`scripts/run_experiments/run_burgers_alpha_tuning.py`. Available viscosity tags
are `0p0031830989`, `0p01`, and `0p001`. The defaults select `nu = 0.01/pi`,
`STAGE = "screen"`, and `ACTION = "check"`. Checking verifies configurations,
reused original outcomes, and unused execution destinations without training or
writing outputs:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
venv/bin/python -m scripts.run_experiments.run_burgers_alpha_tuning
```

The retained campaigns are complete. To read them, set `ACTION = "summarize"`
and `STAGE = "screen"` or `"finalists"` before invoking the command. Only the
two finalists per viscosity have ten-seed YAML rosters; other candidates retain
six. Check and run modes reject already occupied destinations. The default
screening check is intended for the unpromoted screening setup at `66034e7`.

Each active viscosity has six complete `*_alpha_*.yaml` configurations under its
`config/burgers/nu_*/` directory. They retain the selected sigma and introduce
`alpha` and the fixed initial-gradient scale `g_base`. Retained outputs follow
`output/burgers/nu_*/alpha_*/pacmann_sharpness_diffusion/seed_<seed>/`.
The saved identifier `pacmann_sharpness_diffusion` denotes PACMANN with
adaptive diffusion; it is retained for artifact and configuration compatibility.
Only finite adaptive candidates participate in this selection. Historical
three-seed run configurations remain unchanged; their scientific settings must
match the expanded plans, allowing only the documented seed-roster extension.

After execution is separately approved, screening with `ACTION = "run"`
launches alpha batches sequentially. Original alpha values `0.1, 1, 10, 100`
run only seeds 3003–3005; the two new values run seeds 3000–3005. Seeds within
each batch run concurrently. All selected destinations are checked before the
first batch; occupied runs are never skipped, overwritten, or retried.

With `ACTION = "summarize"`, the runner prints every seed and its solution and
residual metrics. Complete screening ranks candidates by mean final solution
relative L2, with exact ties favoring larger alpha. It reports the two leading
candidates; residuals do not affect their selection. Incomplete or failed planned
outcomes block ranking.

For the later finalist stage, extend only those two candidates' YAML seed lists
to 3000–3009 and set `STAGE = "finalists"`. The runner derives the finalists
from the complete six-seed screen and checks the promoted YAMLs. Check mode then
verifies the unused destinations for seeds 3006–3009; run mode executes only
those four additional seeds per finalist. Summarization selects between the two
using all ten outcomes. Other candidates retain six-seed results.

No search expansion is automatic. Preserve any numerical failures and review
them under the recovery policy; do not rank a successful subset. Campaign
READMEs remain manually authored. The accepted constant endpoint at `nu = 0.1`
and the earlier `pi/100` results are retained outside this refinement.

### Previous sigma sweeps

When reproducing this campaign from the repository root, the baseline command
runs only seed 3000 for the bounded spatial-grid check:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
venv/bin/python -m scripts.run_experiments.run_burgers_baseline
```

The [campaign protocol](output/burgers/nu_0p001/sigma_0/README.md) specifies the
comparison, bounded fallback, and stopping rule. After baseline training, run
the checker to compare fixed weights and resolve the common scoring density:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
venv/bin/python -m scripts.post_processing.check_burgers_evaluation_grid
```

To summarize the completed sweep without training,
`ACTION = "summarize"` is selected in `scripts/run_experiments/run_burgers_sigma_tuning.py`.

```bash
venv/bin/python -m scripts.run_experiments.run_burgers_sigma_tuning
```

The [campaign reproduction instructions](output/burgers/nu_0p001/sigma_0/README.md#reproduction)
explain the initial search and its conditional expansion. `CONFIG_PATHS` now
lists all seven completed settings. `BASELINE_SEEDS = [3001, 3002]` selects the
initial continuation after the separate baseline seed; archived configurations
retain all three seeds. Existing run directories cannot be overwritten.
Obtain approval and commit the scientific protocol before starting a new campaign.
Campaign READMEs are maintained manually alongside the outputs.

Tuning configurations are grouped by viscosity under `config/burgers/nu_*/`.
Their filenames identify the viscosity and sigma, including `sigma_0` for the
ordinary PACMANN baseline.
Sigma outputs follow `output/burgers/nu_*/sigma_*/<method>/seed_<seed>/`; campaign
READMEs are stored in each `sigma_*` directory.

The reusable runner is `scripts/run_experiments/run_burgers_campaign.py`; select
its YAML through `CONFIG_PATH`. `config/burgers/burgers_template.yaml` selects the
generated N1024 reference and matched interior populations, retaining the
upstream network and optimizer schedule. It deliberately has no seeds: it is a
starting template, not an approved campaign. Sampling classes remain in
`src/sampling.py`.

Earlier final solution scores use ordinary MSE and relative L2 on 1024 uniform
spatial points, including the boundaries, and the 199 native times through `0.99`.
Chebyshev barycentric interpolation supplies reference values at those points;
model predictions are evaluated directly there. Independent residual RMS uses
a fixed 1024 by 200 interior midpoint grid. The `nu = 0.001` baseline spatial-grid
check supported retaining these densities; solver degree N4096 does not determine
evaluation-grid density.
Final evaluation is batched in groups of 4096. Boundary and initial-condition
RMSE are reported separately.
Training saves optimizer histories, model checkpoints, points, and stage costs.
The runner then calls `scripts/post_processing/analyze_burgers.py` to load the
final checkpoint and compute solution, residual, and constraint errors, save
predictions and metrics, and generate plots. Post-processing uses archived
settings and retains existing predictions and metrics; it can also be run later
without training:

```bash
venv/bin/python -m scripts.post_processing.analyze_burgers --run-dir 'output/burgers/nu_<viscosity>/sigma_<sigma>/<method>/seed_<seed>'
```

`status.json` reports training completion; metrics and diagnostics must also be
present for comparison. Training configurations must provide the template's
`reference_path` and `evaluation` settings.

```bash
venv/bin/python -m pytest --cov=src --cov=scripts.run_experiments.run_burgers_campaign --cov=scripts.run_experiments.run_burgers_sigma_tuning --cov=scripts.post_processing.analyze_burgers --cov-report=term-missing
venv/bin/ruff check src scripts tests
venv/bin/ty check src tests scripts/run_experiments scripts/post_processing/analyze_burgers.py
```

See the [artifact dictionary](docs/output_format.md),
[research context](docs/research_context.md), and [source provenance](references/upstream.md).
