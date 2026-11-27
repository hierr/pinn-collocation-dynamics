# Burgers adaptive diffusion: refined ten-seed evaluation

**Prepared; training has not started.** This scientific evaluation freezes the
alpha selections from `hyperparameter-tuning` checkpoint `137a091`. The
[study design](../../../docs/research_context.md#bounded-alpha-refinement) and
[development results](../../../docs/results.md#bounded-alpha-refinement) give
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

The planned execution uses ten concurrent seeds per viscosity batch on an
RTX 5090 (32 GB), float64, and one PyTorch and BLAS/OpenMP thread per worker.
Allocate the GPU through `CUDA_VISIBLE_DEVICES`. Record any shared-GPU
contention when interpreting runtime. Earlier controls used an RTX 5070;
do not compare raw timings across those GPUs. The later matched RTX 5070
timing check remains pending.

The runner archives complete settings and rejects occupied destinations.
Preserve the original runs; use a different campaign identifier for a new
repetition. Model snapshots support evaluation, not exact training resume.
Artifact meanings are documented in [output format](../../../docs/output_format.md).
Per-seed outcomes and aggregates will be added after evaluation completes.
