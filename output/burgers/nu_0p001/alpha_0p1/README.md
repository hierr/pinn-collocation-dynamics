# Burgers adaptive diffusion: ν = 0.001, α = 0.1

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_0p1.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 57.2536 | 7.20878 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 61.5273 | 7.88505 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 33.8041 | 2.78278 |
| Mean ± sample SD | 50.8617 ± 14.9261 | 5.95887 ± 2.77128 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 10 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-6/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_0p1.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 57.2536 | 7.208778 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 61.52732 | 7.885052 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 33.80408 | 2.782785 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 46.09146 | 2.687764 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 46.60823 | 3.497843 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 83.2058 | 7.386759 |
| Mean ± sample SD | 54.74842 ± 16.98189 | 5.241497 ± 2.492705 |
| Median | 51.93091 | 5.353311 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
