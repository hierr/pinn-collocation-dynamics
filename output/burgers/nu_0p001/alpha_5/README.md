# Burgers adaptive diffusion: ν = 0.001, α = 5

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_5.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p001/burgers_nu_0p001_alpha_5.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 53.71578 | 5.756018 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 58.97438 | 1.867529 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 62.02989 | 6.028715 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 88.2477 | 5.486966 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 79.55358 | 9.668718 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 25.21699 | 8.467007 |
| Mean ± sample SD | 61.28972 ± 22.02188 | 6.212492 ± 2.708341 |
| Median | 60.50213 | 5.892367 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
