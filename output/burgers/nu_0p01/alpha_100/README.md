# Burgers adaptive diffusion: ν = 0.01, α = 100

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_100.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.0115727 | 0.00148175 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0241187 | 0.00132006 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0221883 | 0.00157299 |
| Mean ± sample SD | 0.0192932 ± 0.00675546 | 0.00145826 ± 0.00012809 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 100 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-3/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_100.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.01157273 | 0.001481749 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.02411869 | 0.001320056 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.02218827 | 0.001572987 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.0155393 | 0.0009344974 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.01969414 | 0.001680053 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.02063745 | 0.001206568 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 0.03297648 | 0.001422409 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 0.02206014 | 0.001152875 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 0.02048684 | 0.001147772 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 0.03988368 | 0.001424893 |
| Mean ± sample SD | 0.02291577 ± 0.008140315 | 0.001334386 ± 0.0002256586 |
| Median | 0.0213488 | 0.001371233 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
