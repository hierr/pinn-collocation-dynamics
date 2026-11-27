# Burgers adaptive diffusion: ν = 0.01, α = 20

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_20.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was selected by the ten-seed mean.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_20.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.01667017 | 0.001806723 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.03196368 | 0.001717869 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.02185815 | 0.001475779 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.01681594 | 0.001168801 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.03021623 | 0.001499586 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.01528174 | 0.001137802 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 0.0187392 | 0.001082607 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 0.02415372 | 0.00115647 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 0.02653904 | 0.0008887099 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 0.02514905 | 0.001393639 |
| Mean ± sample SD | 0.02273869 ± 0.005845721 | 0.001332799 ± 0.0002945181 |
| Median | 0.02300593 | 0.00128122 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
