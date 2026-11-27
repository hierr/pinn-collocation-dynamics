# Burgers adaptive diffusion: ν = 0.01, α = 50

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_50.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p01/burgers_nu_0p01_alpha_50.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.01250214 | 0.00149813 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.02566378 | 0.001923991 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.0380169 | 0.001358209 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.0186592 | 0.001189179 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.0222829 | 0.001227916 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.01641262 | 0.001114823 |
| Mean ± sample SD | 0.02225626 ± 0.008969275 | 0.001385375 ± 0.0002966628 |
| Median | 0.02047105 | 0.001293062 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
