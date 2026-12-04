# Burgers adaptive diffusion: refined ten-seed evaluation

**Compact second submission.** All original final configurations, provenance,
status files, and metrics are retained. Complete artifacts are kept only for the
two [saved examples](../../../docs/peer_review.md#inspecting-the-saved-examples).
Full campaign commands below apply to the
[research snapshot](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb);
use the [review README](../../../README.md#setup-and-execution) for the compact
demonstration. Per-seed tables and execution conditions remain as recorded.

**Completed: all ten runs in this campaign and all 30 refined evaluation runs.**
This scientific evaluation freezes the
alpha selections from `hyperparameter-tuning` checkpoint `137a091`. The
[study design](https://github.com/hierr/pinn-collocation-dynamics/blob/6a6a4fbb400a6d78e3c7f232e9b417e1cd96ca03/docs/research_context.md#bounded-alpha-refinement) and
[development results](https://github.com/hierr/pinn-collocation-dynamics/blob/6a6a4fbb400a6d78e3c7f232e9b417e1cd96ca03/docs/results.md#bounded-alpha-refinement) give
the rationale and selection evidence. No sampler mathematics, base sigma,
training budget, point budget, or scoring grid changes in this extension.

| ν | Frozen sigma₀ | Frozen α | Evaluation configuration |
| --- | ---: | ---: | --- |
| 0.01/π | 1e-4 | 0.5 | [YAML](../../../config/burgers_nu_0p0031830989_alpha_0p5_10seed.yaml) |
| 0.01 | 1e-3 | 20 | [YAML](../../../config/burgers_nu_0p01_10seed.yaml) |
| 0.001 | 1e-6 | 20 | [YAML](../../../config/burgers_nu_0p001_10seed.yaml) |

Each batch uses paired seeds **4000–4009** and method identifier
`pacmann_adaptive_diffusion`, giving 30 new runs. At ν = 0.01 and 0.001, add
this method under the existing campaign. Here, alpha 0.5 has a separate campaign
so the completed [alpha 1 outcomes](../burgers_nu_0p0031830989_10seed/README.md)
remain unchanged. Compare against the existing five-method campaigns at each
viscosity; their runs are reused outcomes, not new independent replications.

Evaluate the final model on the same 1,024-by-199 solution grid and separate
1,024-by-200 interior PDE-residual grid used by the existing methods. Keep the
original reference for each viscosity. Report all per-seed errors, mean and
sample SD, paired contrasts, and supplementary trimmed means removing one
minimum and one maximum independently for each metric. Retain numerical
failures and large errors; do not retune on these evaluation seeds. They were
already inspected when motivating this refinement, so this is an exploratory
follow-up rather than untouched confirmation.

## Reproduction and execution conditions

Use the [documented environment](../../../README.md#setup-and-execution).
In `scripts/run_experiments/run_burgers_campaign.py`, select one configuration
from the table through `CONFIG_PATH`, and keep
`METHODS = ["pacmann_adaptive_diffusion"]`. From the repository root:

```bash
venv/bin/python -m scripts.run_experiments.run_burgers_campaign
```

Execution used two RTX 5090 GPUs (32 GB each), float64, and one PyTorch and
BLAS/OpenMP thread per worker. The ν = 0.01/π batch ran ten concurrent seeds on
one GPU; the ν = 0.01 and 0.001 batches shared the second GPU, with ten seeds
each and up to 20 concurrent workers. The overlapping batches finished
independently, so resource contention varied. Allocate GPUs through
`CUDA_VISIBLE_DEVICES` when reproducing these conditions. Earlier controls used an RTX 5070;
do not compare raw timings across those GPUs. The later matched RTX 5070
timing check remains pending.

The runner archives complete settings and rejects occupied destinations.
Preserve the original runs; use a different campaign identifier for a new
repetition. Model snapshots support evaluation, not exact training resume.
Artifact meanings are documented in [output format](../../../docs/output_format.md).
All final checkpoints reproduced saved predictions and the five scientific
error metrics. Initial point designs match the original controls; constraints
remain fixed and physics points are unchanged during L-BFGS.


## Final outcomes

Solution L2 is percent. All ten seeds are retained; SD is the sample standard
deviation. Trimmed means remove one minimum and one maximum independently
for solution L2 and residual RMS. Training seconds exclude final evaluation
and reflect the declared GPU concurrency; they do not measure isolated sampler cost.

| Seed | Solution MSE | Solution L2 (%) | Residual RMS | Boundary RMSE | Initial RMSE | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [4000](pacmann_adaptive_diffusion/seed_4000/metrics.json) | 1.251513e-07 | 0.05748758 | 0.005062608 | 0.0001076725 | 0.0003587262 | 7922.579 |
| [4001](pacmann_adaptive_diffusion/seed_4001/metrics.json) | 6.3851e-08 | 0.04106202 | 0.004586296 | 0.0001348955 | 0.0002902153 | 8012.772 |
| [4002](pacmann_adaptive_diffusion/seed_4002/metrics.json) | 2.258135e-07 | 0.07722028 | 0.006056511 | 0.0001422826 | 0.0003240262 | 8022.742 |
| [4003](pacmann_adaptive_diffusion/seed_4003/metrics.json) | 7.35176e-08 | 0.04406077 | 0.002960518 | 0.00013565 | 0.0002860903 | 8056.995 |
| [4004](pacmann_adaptive_diffusion/seed_4004/metrics.json) | 1.02553e-07 | 0.05203921 | 0.004614326 | 0.0001533096 | 0.0003545288 | 7982.152 |
| [4005](pacmann_adaptive_diffusion/seed_4005/metrics.json) | 2.038718e-06 | 0.2320251 | 0.004518529 | 0.0001061419 | 0.0002878622 | 8072.115 |
| [4006](pacmann_adaptive_diffusion/seed_4006/metrics.json) | 8.166849e-08 | 0.04643909 | 0.00797262 | 0.0001355072 | 0.0002612821 | 8062.719 |
| [4007](pacmann_adaptive_diffusion/seed_4007/metrics.json) | 8.183523e-07 | 0.1470031 | 0.004767173 | 0.0001800016 | 0.0002074473 | 7962.743 |
| [4008](pacmann_adaptive_diffusion/seed_4008/metrics.json) | 4.758718e-07 | 0.1120989 | 0.004291239 | 0.0001575312 | 0.0002416958 | 7958.443 |
| [4009](pacmann_adaptive_diffusion/seed_4009/metrics.json) | 3.384946e-07 | 0.09454364 | 0.00377207 | 0.0001671377 | 0.0003958437 | 7848.857 |
| Mean ± sample SD | 4.343992e-07 ± 6.122274e-07 | 0.09039798 ± 0.06054586 | 0.004860189 ± 0.001355511 | 0.000142013 ± 2.366988e-05 | 0.0003007718 ± 5.781241e-05 | 7990.212 ± 70.21922 |
| 10% trimmed mean | — | 0.07886158 | 0.004708594 | — | — | — |

### Paired contrasts

Differences are adaptive diffusion minus the named comparator, over the same
ten seeds. Solution differences are percentage points; residual differences
retain RMS units. Counts are improved / tied / worse.

| Comparator | Solution difference, mean ± sample SD | Improved / tied / worse | Residual difference, mean ± sample SD | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| Fixed Hammersley | -6.704733 ± 20.10316 | 10 / 0 / 0 | -0.439601 ± 1.307986 | 10 / 0 / 0 |
| Random resampling | -0.3575396 ± 0.3339658 | 9 / 0 / 1 | -0.0152229 ± 0.009446591 | 10 / 0 / 0 |
| RAD | -0.3346273 ± 1.111859 | 6 / 0 / 4 | -0.01003189 ± 0.02606372 | 5 / 0 / 5 |
| PACMANN | -11.82293 ± 25.06877 | 5 / 0 / 5 | -0.5890705 ± 1.242224 | 6 / 0 / 4 |
| Constant diffusion | -12.63881 ± 23.53362 | 5 / 0 / 5 | -0.7745299 ± 1.557827 | 7 / 0 / 3 |
| Initial adaptive α = 1 | -19.12041 ± 32.76811 | 7 / 0 / 3 | -1.302906 ± 2.172307 | 7 / 0 / 3 |

The [study-level synthesis](https://github.com/hierr/pinn-collocation-dynamics/blob/6a6a4fbb400a6d78e3c7f232e9b417e1cd96ca03/docs/results.md#refined-adaptive-diffusion-evaluation)
compares regimes and records the limitations of this exploratory follow-up.
