# Burgers adaptive diffusion: ν = 0.01/π, α = 10

The [shared protocol and execution conditions](../../nu_0p0031830989/alpha_0p1/README.md)
define the comparison, archived controls, selection rule, and reproduction command.
This candidate's complete scientific settings are in
[the configuration](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_10.yaml).
See the [cross-viscosity development results](../../../../docs/results.md#adaptive-diffusion-development)
for the selected settings and limitations.

## Initial three-seed outcomes

All three planned development seeds completed. Solution relative L2 is reported
in percent; PDE-residual RMS is unnormalized. Aggregates retain every seed and
use the arithmetic mean and sample standard deviation.

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.0443626 | 0.00302997 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.0969216 | 0.00453009 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.12703 | 0.00700514 |
| Mean ± sample SD | 0.0894383 ± 0.0418389 | 0.00485507 ± 0.00200741 |

The [study-level comparison](../../../../docs/results.md#adaptive-diffusion-development)
selects α = 1 at this viscosity using all four finite candidates and the
[archived constant-diffusion control](../sigma_1e-4/README.md).
Ordinary PACMANN remains a comparison baseline.

## Bounded alpha refinement

The six-seed screen uses 3000–3005. This candidate was a finalist and was extended to seeds 3000–3009.
All 10 planned outcomes are complete. This alpha was not selected.

The [shared procedure](../../../../README.md#adaptive-diffusion-development)
and [study rationale](../../../../docs/research_context.md#bounded-alpha-refinement)
define seed reuse, execution conditions, and the mean-based decision rule.
See [cross-candidate results](../../../../docs/results.md#bounded-alpha-refinement)
and the [artifact dictionary](../../../../docs/output_format.md).
Complete settings are in [the YAML](../../../../config/burgers/nu_0p0031830989/burgers_nu_0p0031830989_alpha_10.yaml).

| Seed | Final solution relative L2 (%) | Final PDE-residual RMS |
| --- | ---: | ---: |
| [3000](pacmann_sharpness_diffusion/seed_3000/metrics.json) | 0.04436263 | 0.003029965 |
| [3001](pacmann_sharpness_diffusion/seed_3001/metrics.json) | 0.09692165 | 0.004530095 |
| [3002](pacmann_sharpness_diffusion/seed_3002/metrics.json) | 0.1270305 | 0.007005139 |
| [3003](pacmann_sharpness_diffusion/seed_3003/metrics.json) | 0.1173133 | 0.004895135 |
| [3004](pacmann_sharpness_diffusion/seed_3004/metrics.json) | 0.02553236 | 0.003477516 |
| [3005](pacmann_sharpness_diffusion/seed_3005/metrics.json) | 0.05332055 | 0.003166174 |
| [3006](pacmann_sharpness_diffusion/seed_3006/metrics.json) | 0.06467262 | 0.004623193 |
| [3007](pacmann_sharpness_diffusion/seed_3007/metrics.json) | 0.1641819 | 0.007066953 |
| [3008](pacmann_sharpness_diffusion/seed_3008/metrics.json) | 0.2011843 | 0.00337983 |
| [3009](pacmann_sharpness_diffusion/seed_3009/metrics.json) | 0.03084765 | 0.003317028 |
| Mean ± sample SD | 0.09253675 ± 0.05933937 | 0.004449103 ± 0.001514781 |
| Median | 0.08079713 | 0.004003805 |

All planned seeds and large-error outcomes are retained. Earlier three-seed
summaries remain the initial development results; original run artifacts and
archived seed rosters are unchanged.
