# Burgers adaptive diffusion: ν = 0.01, α = 0.1

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_0p1.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.028871 | 0.00141999 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0620485 | 0.00178559 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0278895 | 0.00160791 |
| Mean ± sample SD | 0.039603 ± 0.0194445 | 0.0016045 ± 0.000182823 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 100 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-3/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_0p1.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.02887103 | 0.001419993 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.06204848 | 0.001785591 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.02788952 | 0.001607914 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.05087892 | 0.001346096 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.02246634 | 0.001946228 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.04809193 | 0.001369357 |
| Mean ± sample SD | 0.04004104 ± 0.01579812 | 0.001579196 ± 0.0002457029 |
| Median | 0.03848148 | 0.001513953 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
