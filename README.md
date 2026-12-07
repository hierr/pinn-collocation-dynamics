# PINN Collocation Dynamics — second submission

We study whether adapting collocation-point locations improves PINN accuracy in
problems with steep solution gradients, and whether adding constant or
gradient-controlled diffusion improves PACMANN. We use one-dimensional viscous
Burgers at several viscosities to compare solution regimes.

Original [PACMANN](https://doi.org/10.1016/j.cma.2025.118723) moves collocation
points by coordinate ascent, without Gaussian point noise. In the first
submission, we proposed adding **constant Gaussian diffusion** to PACMANN and
compared that extension with original PACMANN, fixed
[Hammersley](https://doi.org/10.1007/978-94-009-5819-7), random resampling, and
[RAD](https://doi.org/10.1016/j.cma.2022.115671) across five Burgers viscosities.

This second submission adds **adaptive diffusion**: gradient-dependent
attenuation of the Gaussian noise introduced by our first extension, using an
attenuation function inspired by
[Perona and Malik](https://doi.org/10.1109/34.56205).

The comparisons use ten paired seeds per method and viscosity, with matching
initial network weights and training points. The five-method study covers
nu = 0.1, pi/100, 0.01, 0.01/pi, and 0.001. Adaptive diffusion was then evaluated
at 0.01, 0.01/pi, and 0.001 using the same evaluation seeds. At nu = 0.1,
parameter selection favored constant diffusion, so its results are reused
without additional training. The pi/100 case has five-method results only.

Start with the [peer-review guide](docs/peer_review.md) for the questions,
controller equation, experimental pipeline, implementation route, and findings.
Then see [results](docs/results.md) and the
[adaptive-diffusion presentation](docs/presentation_adaptive_diffusion/presentation.pdf).
The [first presentation](docs/presentation/presentation.pdf) supplies the earlier
study recap.

Full bibliographic references are available in the
[review guide](docs/peer_review.md#references).

## What to review

| Goal | Entry point |
| --- | --- |
| Understand the extension and its rationale | [Review guide](docs/peer_review.md) |
| Read the numerical implementation | [Problem](src/burgers.py), [sampling](src/sampling.py), [training](src/train.py) |
| Assess all outcomes | [Results](docs/results.md), per-seed final records, and shared figures |
| Inspect a complete PACMANN run | [PACMANN, seed 4000](output/burgers/burgers_nu_0p0031830989_10seed/pacmann_adam/seed_4000/) |
| Inspect a complete adaptive-diffusion run | [Adaptive diffusion, seed 4000](output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/pacmann_adaptive_diffusion/seed_4000/) |
| Try the optional short demo | [Runner](scripts/run_peer_review.py) and [configuration](config/peer_review.yaml) |
| Interpret retained files | [Artifact dictionary](docs/output_format.md) |

## Getting this branch

For a compact checkout:

```bash
git clone --single-branch --branch peer-review-2 --depth 1 \
  https://github.com/hierr/pinn-collocation-dynamics.git
cd pinn-collocation-dynamics
```

A full clone also downloads earlier history and larger research artifacts.
The review commands use this branch's files without requiring that history.

## Setup and execution

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on Linux x86_64. The lockfile
pins [DeepXDE 1.14.0](https://doi.org/10.1137/19M1274067), PyTorch 2.7.1,
NumPy 2.3.1, SciPy 1.16.0, and Matplotlib 3.10.3. The implementation uses the
PyTorch backend and float64.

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
base noise amplitude sigma = 1e-4, attenuation parameter alpha = 0.5, and the
study's network architecture and point budgets.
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

## Retained evidence

This branch retains final records for **290 trained models**:

- 250 from the five-method comparison at five viscosities, with ten seeds per
  method and viscosity.
- 30 from adaptive diffusion at three viscosities after expanded parameter
  selection, with ten seeds per viscosity.
- Ten from an earlier adaptive-diffusion test at nu = 0.01/pi. That test did not
  improve on constant diffusion, leading us to repeat parameter selection with
  more development seeds. Its outcomes are
  [reported separately](docs/results.md#initial-adaptive-evaluation).

The comparison figures use the first two groups: **280 distinct models**. The
reused constant-diffusion results at nu = 0.1 are not additional trained models.
Each model retains its original configuration, metadata, completion status, and
final metrics. The two complete examples also include weights, points,
predictions, training records, and diagnostics.

The scientific modules, standard post-processing, datasets, dependency lock,
and frozen campaign configurations are unchanged from
[research checkpoint `6a6a4fbb`](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb).
Full run artifacts, campaign execution code, and reproducible figure-generation
scripts remain at that checkpoint. Hyperparameter-tuning outcomes are retained
at the [tuning checkpoint](https://github.com/hierr/pinn-collocation-dynamics/tree/137a091).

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
