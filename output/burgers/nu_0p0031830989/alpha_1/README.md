# Burgers adaptive diffusion: ν = 0.01/π, α = 1

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_1.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.092611 | 0.0042348 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0702095 | 0.00354918 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0429846 | 0.00650969 |
| Mean ± sample SD | 0.0686017 ± 0.0248522 | 0.00476455 ± 0.00154972 |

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
Complete settings are in [the YAML](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_1.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.09261098 | 0.004234797 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.07020952 | 0.003549177 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.04298464 | 0.00650969 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.4418301 | 0.005444213 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.08676748 | 0.00357784 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.05402305 | 0.003368274 |
| Mean ± sample SD | 0.1314043 ± 0.1532398 | 0.004447332 ± 0.001266438 |
| Median | 0.0784885 | 0.003906319 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
