# Burgers adaptive diffusion: ν = 0.01/π, α = 0.5

Scientific settings are in [the configuration](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_0p5.yaml).


## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was selected by the ten-seed mean.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_0p5.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.06297407 | 0.003334982 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0996227 | 0.004619608 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.05005613 | 0.003677028 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.04009118 | 0.004852851 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.08833789 | 0.002781282 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.04262059 | 0.00320197 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 0.08192129 | 0.005953658 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 0.1210666 | 0.003524077 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 0.04522425 | 0.004924343 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 0.146075 | 0.006193059 |
| Mean ± sample SD | 0.07779897 ± 0.03628282 | 0.004306286 ± 0.001180821 |
| Median | 0.07244768 | 0.004148318 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
