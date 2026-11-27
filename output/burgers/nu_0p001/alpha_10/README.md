# Burgers adaptive diffusion: ν = 0.001, α = 10

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_10.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 22.3662 | 1.34628 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 50.5653 | 4.49418 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 50.3468 | 2.99687 |
| Mean ± sample SD | 41.0928 ± 16.218 | 2.94578 ± 1.57457 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 10 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-6/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_10.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 22.36621 | 1.346282 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 50.56532 | 4.494183 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 50.34676 | 2.99687 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 47.807 | 2.819359 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 62.7335 | 6.263417 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 79.32276 | 9.125485 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 55.35994 | 3.049243 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 73.96348 | 8.645791 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 67.86111 | 6.084981 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 43.66976 | 2.31661 |
| Mean ± sample SD | 55.39958 ± 16.53735 | 4.714222 ± 2.700769 |
| Median | 52.96263 | 3.771713 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
