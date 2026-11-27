# Burgers adaptive diffusion: ν = 0.01/π, α = 100

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_100.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 69.8004 | 4.69545 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0653135 | 0.00436057 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.13447 | 0.00360306 |
| Mean ± sample SD | 23.3334 ± 40.2416 | 1.5678 ± 2.70862 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 1 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-4/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_100.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 69.80045 | 4.695447 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.06531352 | 0.004360571 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.1344697 | 0.003603061 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.08001928 | 0.004178368 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.06234935 | 0.005025698 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.134088 | 0.002524611 |
| Mean ± sample SD | 11.71278 ± 28.45705 | 0.7858565 ± 1.9153 |
| Median | 0.1070537 | 0.004269469 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
