# PINN Collocation Dynamics — second peer review

Original PACMANN moves collocation points by coordinate ascent, without Gaussian
point noise. In the first submission, we proposed adding **constant Gaussian
diffusion** to PACMANN and compared that extension with original PACMANN, fixed
Hammersley, random resampling, and
[RAD](https://doi.org/10.1016/j.cma.2022.115671) across five Burgers viscosities.

This second submission adds **adaptive diffusion**: gradient-dependent
attenuation of the Gaussian noise introduced by our first extension. The first
comparison is retained alongside the initial and refined adaptive results.

Start with the [peer-review guide](docs/peer_review.md) for the questions,
controller equation, experimental pipeline, implementation route, and findings.
Then see [results](docs/results.md) and the
[adaptive-diffusion presentation](docs/presentation_adaptive_diffusion/presentation.pdf).
The [first presentation](docs/presentation/presentation.pdf) supplies the earlier
study recap.

## What to review

| Goal | Entry point |
| --- | --- |
| Understand the extension and its rationale | [Review guide](docs/peer_review.md) |
| Read the numerical implementation | [Problem](src/burgers.py), [sampling](src/sampling.py), [training](src/train.py) |
| Assess all outcomes | [Results](docs/results.md), 290 compact final records, and shared figures |
| Inspect the original full example | [PACMANN, seed 4000](output/burgers/burgers_nu_0p0031830989_10seed/pacmann_adam/seed_4000/) |
| Inspect the new full example | [Adaptive diffusion, seed 4000](output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/pacmann_adaptive_diffusion/seed_4000/) |
| Try the optional short demo | [Runner](scripts/run_peer_review.py) and [configuration](config/peer_review.yaml) |
| Interpret retained files | [Artifact dictionary](docs/output_format.md) |

The scientific modules, standard post-processing, accepted datasets, dependency
lock, and frozen campaign configurations are unchanged from research checkpoint
[`6a6a4fbb`](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb).
Each of the 290 trained evaluations retains its original configuration,
metadata, status, and final metrics. Two examples also retain complete models,
points, predictions, training records, and diagnostics. Full artifacts, campaign
execution code, and reproducible figure-generation scripts remain at that fixed
research checkpoint.

Current comparisons use **280 distinct trained models**: the original 250 plus
30 refined adaptive evaluations. Ten initial alpha-1 evaluations remain visible
as earlier evidence. At nu = 0.1 the selected adaptive procedure reuses constant
diffusion; pi/100 has no adaptive evaluation. These are not additional trained
replications. Development outcomes remain on the linked tuning branch.

## Getting this branch

For a compact checkout after this branch is published:

```bash
git clone --single-branch --branch peer-review-2 --depth 1 \
  https://github.com/hierr/pinn-collocation-dynamics.git
cd pinn-collocation-dynamics
```

A full clone also downloads earlier history and larger research artifacts.
The review commands use this branch's files without requiring that history.

## Setup and execution

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on Linux x86_64. The lockfile
pins DeepXDE 1.14.0, PyTorch 2.7.1, NumPy 2.3.1, SciPy 1.16.0, and Matplotlib
3.10.3. The implementation uses the PyTorch backend and float64.

From the repository root:

```bash
uv venv --python 3.12 venv
VIRTUAL_ENV="$PWD/venv" uv sync --active --locked
```

**Optional short training demonstration:**

```bash
venv/bin/python -m scripts.run_peer_review
```

The script selects one method through `METHOD`, defaulting to
`pacmann_adaptive_diffusion`, and one YAML through `CONFIG_PATH`. All six methods
are available in the demo configuration. The default uses nu = 0.01/pi,
sigma = 1e-4, alpha = 0.5, and the research architecture and point budgets.
It reduces training to seed 0, 500 Adam steps, one short L-BFGS stage, and smaller
evaluation grids. This is an engineering demonstration, with no expected
accuracy or method advantage; it does not reproduce the ten-seed study.

Outputs go to
`output/burgers/peer_review_2_demo/pacmann_adaptive_diffusion/seed_0/`.
The runner refuses to overwrite an existing run. For a repeat, change the YAML's
`campaign` to a new name such as `peer_review_2_demo_2`.

CUDA is used when available and CPU otherwise. Optionally prefix the command
with `CUDA_VISIBLE_DEVICES=''` to force CPU execution. Reviewers can inspect
the two retained complete examples without training or recomputing their scores.

The original evaluation used an RTX 5070; adaptive evaluations used RTX 5090s
with different concurrency. Their raw training times are not direct sampler
cost comparisons. The [guide](docs/peer_review.md#study-design) gives the relevant
conditions and limitations.

## Contents

```text
src/                         Unchanged scientific implementation and artifact handling
scripts/run_peer_review.py   Optional one-method engineering demonstration
scripts/post_processing/     Standard saved-run evaluation and diagnostics
config/                      Demo, template, and six frozen campaign configurations
data/                        Original reference and five generated references
docs/                        Review guide, results, artifact dictionary, figures, PDFs
output/                      All 290 final records and two complete trained examples
references/                  Immutable upstream source and attribution
tests/                       Numerical, execution, and retained-evidence checks
```
