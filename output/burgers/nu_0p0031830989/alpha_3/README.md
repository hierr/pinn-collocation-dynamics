# Burgers adaptive diffusion: ν = 0.01/π, α = 3

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_3.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was not extended beyond the six-seed screen.
All 6 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_3.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.0364286 | 0.003313528 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.1415397 | 0.003807851 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.2032753 | 0.003902835 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.04750029 | 0.003897737 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.03253449 | 0.002893999 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.08828519 | 0.003208937 |
| Mean ± sample SD | 0.09159394 ± 0.06848904 | 0.003504148 ± 0.0004247037 |
| Median | 0.06789274 | 0.00356069 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
