# Burgers adaptive diffusion: ν = 0.001, α = 100

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_100.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 75.8897 | 4.90928 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 59.2436 | 5.54163 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 83.0685 | 8.76258 |
| Mean ± sample SD | 72.734 ± 12.2219 | 6.4045 ± 2.0665 |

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
Complete settings are in [the YAML](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_100.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 75.88975 | 4.909275 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 59.24361 | 5.541627 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 83.06853 | 8.762585 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 50.22617 | 8.002 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 68.08551 | 4.388711 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 24.41655 | 2.57739 |
| Mean ± sample SD | 60.15502 ± 21.03404 | 5.696931 ± 2.315127 |
| Median | 63.66456 | 5.225451 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
