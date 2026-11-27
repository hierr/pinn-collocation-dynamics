# Burgers adaptive diffusion: ν = 0.01, α = 10

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_10.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.0155322 | 0.00137912 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0288414 | 0.00199123 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0152247 | 0.00156529 |
| Mean ± sample SD | 0.0198661 ± 0.00777436 | 0.00164522 ± 0.000313785 |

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
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_10.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.01553223 | 0.001379123 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0288414 | 0.001991235 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.01522466 | 0.001565291 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.02597954 | 0.00117351 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.02993025 | 0.001890311 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.01942524 | 0.0011654 |
| Mean ± sample SD | 0.02248889 ± 0.006610037 | 0.001527478 ± 0.0003539917 |
| Median | 0.02270239 | 0.001472207 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
