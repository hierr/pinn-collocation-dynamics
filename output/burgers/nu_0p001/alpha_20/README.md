# Burgers adaptive diffusion: ν = 0.001, α = 20

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_20.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was selected by the ten-seed mean.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_20.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 25.60759 | 3.334924 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 40.86001 | 3.290019 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 22.11792 | 1.600021 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 54.66554 | 5.411933 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 47.84705 | 3.281155 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 73.90565 | 7.401654 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 5.178802 | 0.6691648 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 29.43218 | 3.965869 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 91.26641 | 6.041174 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 23.9219 | 2.564422 |
| Mean ± sample SD | 41.48031 ± 26.12561 | 3.756034 ± 2.041665 |
| Median | 35.1461 | 3.312472 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
