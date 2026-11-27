# Burgers adaptive diffusion: ν = 0.01, α = 1

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_1.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.0181287 | 0.0018226 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0373275 | 0.00158338 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0305176 | 0.00123568 |
| Mean ± sample SD | 0.0286579 ± 0.0097336 | 0.00154722 ± 0.000295124 |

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
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_1.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.01812866 | 0.001822601 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.03732753 | 0.001583375 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.03051765 | 0.001235683 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.01626267 | 0.00125923 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.0483087 | 0.002070698 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.02448069 | 0.001220329 |
| Mean ± sample SD | 0.02917098 ± 0.01220779 | 0.001531986 ± 0.0003568277 |
| Median | 0.02749917 | 0.001421303 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
