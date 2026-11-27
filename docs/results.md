# Experimental results

This document consolidates scientific comparisons for quick access. Link each
table or figure to its campaign README, retained artifacts, and relevant study phase.
Identify the metric, units, planned/completed seed counts, variability, and
whether a comparison concerns tuning or frozen-setting evaluation. Include brief
interpretation and limitations needed to understand each comparison; broader
study decisions belong in [research context](research_context.md).

## Earlier development at ν = 0.01/π

The [controlled N1024 Burgers sigma sweep](../output/burgers/nu_0p0031830989/sigma_0/README.md)
completed all 15 planned runs with no failures. It used three paired development
seeds per setting on the generated `N1024` reference at `nu = 0.01/pi`. This is
hyperparameter tuning, not the frozen-setting evaluation.
Solution relative L2 uses the common 1,024-by-199 solution grid; residual RMS
uses the independent 1,024-by-200 interior midpoint grid.

| Sigma | Final solution relative L2, mean ± sample SD (%) | Mean paired change vs. sigma 0 (percentage points) | Seeds improved | Mean training time per run (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.140387 ± 0.0970043 | — | — | 928.8 |
| 1e-5 | 0.0951455 ± 0.0907051 | -0.0452411 | 2/3 | 925.1 |
| 1e-4 | **0.0796273 ± 0.0464911** | **-0.0607594** | 2/3 | 927.8 |
| 1e-3 | 0.129885 ± 0.0412965 | -0.0105021 | 1/3 | 920.1 |
| 1e-2 | 0.18753 ± 0.0879229 | +0.0471435 | 1/3 | 928.1 |

Sigma `1e-4` is the development-selected candidate because it had the lowest
mean final solution relative L2. Paired changes are diffusion minus the
same-seed sigma-0 errors; negative values indicate lower error. The sample
SD describes variation across the three seeds.
Training times include compilation and optimizer stages, and exclude
post-processing.

Residual error was evaluated with the same three seeds at the solution-selected
sigma, without choosing a separate residual-optimal value.

| Sigma | Final PDE-residual RMS, mean ± sample SD | Mean paired change vs. sigma 0 | Seeds improved |
| ---: | ---: | ---: | ---: |
| 0 | 0.00432176 ± 0.000872872 | — | — |
| 1e-4 | **0.00364778 ± 0.000266738** | **-0.000673973** | 2/3 |

At this one viscosity, both mean solution error and mean residual RMS were lower
at the selected candidate than at sigma 0, with improvement in two of three
paired seeds for each outcome. The small development sample and single
viscosity do not establish a general diffusion benefit or a sharpness effect.
The candidate remains to be assessed on new seeds in the frozen-setting
evaluation. DeepXDE's batched L-BFGS stopping exceeded the configured iteration
limit in some stages, so these runs share optimizer settings but have different
realized work; see the [campaign limitation](../output/burgers/nu_0p0031830989/sigma_0/README.md#optimizer-work).
Per-seed values and full run records are in the campaign artifacts.
See the [study design and next phase](research_context.md#current-development-and-evaluation-plan).

## Diffusion tuning at ν = 0.01

The [ν = 0.01 sweep](../output/burgers/nu_0p01/sigma_0/README.md)
completed all 15 planned runs with no numerical failures: ordinary PACMANN and
four positive diffusion coefficients, each on development seeds 3000–3002.
It uses the generated N1024 reference at **0.01**, not `0.01/pi`.
The evaluation grids match the earlier sweep. Sigma zero is a comparison
baseline only; select among positive candidates by mean final solution relative L2.

| Sigma | Final solution relative L2, mean ± sample SD (%) | Mean paired change vs. sigma 0 (percentage points) | Seeds improved |
| ---: | ---: | ---: | ---: |
| 0 | 0.0289837 ± 0.0112685 | — | — |
| 1e-5 | 0.0309733 ± 0.00809073 | +0.00198960 | 1/3 |
| 1e-4 | 0.0343620 ± 0.0142494 | +0.00537824 | 1/3 |
| **1e-3** | **0.0262913 ± 0.00596281** | **-0.00269247** | 2/3 |
| 1e-2 | 0.0424632 ± 0.00330482 | +0.0134794 | 1/3 |

Select **sigma = 1e-3**; its interior position requires no search expansion.
Residual error is evaluated at this solution-selected setting.

| Sigma | Final PDE-residual RMS, mean ± sample SD | Mean paired change vs. sigma 0 | Seeds improved |
| ---: | ---: | ---: | ---: |
| 0 | 0.00187201 ± 0.0000839024 | — | — |
| 1e-3 | 0.00173037 ± 0.000505739 | -0.000141638 | 2/3 |

Mean solution error is 9.29% lower and mean residual RMS is 7.57% lower than
ordinary PACMANN on these development seeds. The small selection sample does
not establish a held-out diffusion benefit or a sharpness effect. The reference
passed structural checks, without independent accuracy certification at this
viscosity. Per-seed outcomes, execution conditions, and optimizer-work limitations
are in the campaign README and artifacts. No ten-seed evaluation at this
viscosity has started.

## Diffusion tuning at nu = 0.1

The [nu = 0.1 development sweep](../output/burgers/nu_0p1/sigma_0/README.md)
completed all 21 planned runs without numerical failures. It compared ordinary
PACMANN with six positive settings, including one approved lower-boundary
expansion, using paired development seeds 3000-3002. The reference at stored
viscosity 0.1 passed structural and loader checks but has no independent
numerical-accuracy certification at this viscosity. Solution relative L2 is
reported in percent; paired changes are percentage points.

| Sigma | Final solution relative L2, mean ± sample SD (%) | Mean paired change vs. sigma 0 (percentage points) | Seeds improved | Mean training time per run (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0177093 ± 0.00715926 | - | - | 9344.3 |
| 1e-7 | 0.0122791 ± 0.00109882 | -0.00543022 | 2/3 | 8951.1 |
| 1e-6 | 0.0129587 ± 0.00294386 | -0.00475061 | 2/3 | 9373.4 |
| **1e-5** | **0.00961106 ± 0.00186134** | **-0.00809823** | **3/3** | 9417.0 |
| 1e-4 | 0.0168219 ± 0.00633167 | -0.000887435 | 2/3 | 8736.4 |
| 1e-3 | 0.0150394 ± 0.0111366 | -0.00266984 | 2/3 | 9192.9 |
| 1e-2 | 0.0288924 ± 0.0084914 | +0.0111831 | 1/3 | 9310.8 |

The positive candidate with the lowest mean final solution relative L2 was
selected, with exact ties assigned to the smaller positive value; sigma zero
was a comparison baseline only. The selected sigma = 1e-5 is interior among
the tested positive settings. Mean solution error was 45.73% lower than the
baseline on these development seeds. Residual error was assessed at the same
selected setting, without separate tuning.

| Sigma | Final PDE-residual RMS, mean ± sample SD | Mean paired change vs. sigma 0 | Seeds improved |
| ---: | ---: | ---: | ---: |
| 0 | 0.00115176 ± 0.000400647 | - | - |
| **1e-5** | **0.000773829 ± 0.000180949** | **-0.000377936** | **3/3** |

These three-seed development results do not establish held-out performance or
a general diffusion benefit across viscosities. Per-seed outcomes, search
history, execution conditions, and provenance are in the campaign README and
tracked artifacts. Training times reflect three-way GPU concurrency; they are
not directly comparable with ten-way evaluation timing.

## Diffusion tuning at pi/100

The [π/100 tuning campaign](../output/burgers/nu_0p031415927/sigma_0/README.md)
completed all 15 planned runs without numerical failures. It used paired seeds
3000–3002 and the restored N1024 reference, stored at viscosity
0.031415926535897934. The reference passed structural and loader checks, but
its numerical accuracy is not independently certified. All runs record source
revision `cb6c6e8`; all 15 final checkpoints independently reproduced the five
saved error metrics on CPU.

The positive sigma with the lowest mean final solution relative L2 was selected.
Exact ties favor the smaller positive value; sigma zero is a comparison baseline
only. The interior positive winner was **sigma = 1e-4**, so no search expansion
was required. Solution L2 is reported as percent and paired changes as
percentage points.

| Sigma | Final solution relative L2, mean ± sample SD (%) | Mean paired change vs. sigma 0 (percentage points) | Improved / 3 | Mean training seconds per run |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0135490 ± 0.00717480 | — | — | 3239.2 |
| 1e-5 | 0.0157212 ± 0.00568930 | +0.00217220 | 1/3 | 3165.9 |
| **1e-4** | **0.0142509 ± 0.00391486** | **+0.000701916** | **1/3** | 3296.5 |
| 1e-3 | 0.0169627 ± 0.00251858 | +0.00341373 | 1/3 | 3252.4 |
| 1e-2 | 0.0327593 ± 0.0102919 | +0.0192103 | 0/3 | 3163.9 |

The sigma-zero baseline had a lower mean solution error than every positive
candidate. The accepted positive-only rule still selects sigma 1e-4 for
evaluation. At that setting, mean residual RMS was 0.000968064 ± 0.000112133,
versus 0.000959376 ± 0.000249007 for sigma zero; the paired residual difference
was +0.00000868754 ± 0.000154842, with lower residual in one of three seeds.
Residual was assessed at the solution-selected sigma and did not select a
different setting.

Each run used 35,000 Adam steps. Mean ± sample SD observed L-BFGS iterations and
function evaluations per run were:

| Sigma | L-BFGS iterations | L-BFGS function evaluations |
| ---: | ---: | ---: |
| 0 | 16891 ± 656.2 | 27411.7 ± 2907.3 |
| 1e-5 | 16463 ± 482.6 | 26983.7 ± 1371.1 |
| **1e-4** | **17101.7 ± 486.1** | **28792 ± 2102.0** |
| 1e-3 | 16828 ± 581.7 | 27838.3 ± 1712.9 |
| 1e-2 | 16368 ± 83.1 | 27014 ± 2628.0 |

Training times include compilation and training, exclude post-processing, and
reflect three concurrent seeds on one RTX 5070 using float64. The small
development sample does not establish held-out performance, a general
diffusion benefit, or a sharpness effect. The selected setting is frozen for
the separate ten-seed evaluation on new seeds after transfer to `main`.

## Diffusion tuning at ν = 0.001

The [ν = 0.001 tuning campaign](../output/burgers/nu_0p001/sigma_0/README.md)
completed all 21 planned runs without reported execution failures: ordinary
PACMANN and six positive coefficients on paired development seeds 3000–3002.
The initial boundary winner, `sigma = 1e-5`, triggered the approved expansion
to `1e-7` and `1e-6`. All outcomes are retained.

The N4096 working reference has N2048–N4096 solution disagreement of 0.00964855%
relative L2; this is refinement evidence, not an absolute error bound. The
baseline spatial-grid check supported the common 1,024-by-199 solution grid
and 1,024-by-200 residual midpoint grid. All 21 restored final checkpoints
reproduced their saved predictions and five error metrics. Reference and
evaluation limitations are recorded in the campaign README.

| Sigma | Final solution relative L2, mean ± sample SD (%) | Mean paired change vs. sigma 0 (percentage points) | Improved / 3 |
| ---: | ---: | ---: | ---: |
| 0 | 41.75898 ± 28.78297 | — | — |
| 1e-7 | 59.98023 ± 17.72189 | +18.22125 | 0/3 |
| **1e-6** | **44.16674 ± 36.08290** | **+2.40776** | **1/3** |
| 1e-5 | 54.57271 ± 20.69209 | +12.81373 | 1/3 |
| 1e-4 | 70.95560 ± 18.66465 | +29.19662 | 0/3 |
| 1e-3 | 62.27386 ± 17.67351 | +20.51488 | 1/3 |
| 1e-2 | 58.15774 ± 14.10763 | +16.39876 | 0/3 |

Freeze **sigma = 1e-6** under the predeclared positive-only rule. It is interior
among tested positive values, so no further expansion is required. Sigma zero
had lower mean solution error than every positive candidate. At the selected
setting, individual solution errors were 78.27303%, 47.83910%, and 6.38810%;
the improvement is confined to seed 3002 and does not establish a diffusion
benefit. These are large and highly variable errors under the fixed training
budget, despite successful execution and reproducible scoring.

Residual error was assessed at the same solution-selected setting:

| Sigma | Final PDE-residual RMS, mean ± sample SD | Mean paired change vs. sigma 0 | Improved / 3 |
| ---: | ---: | ---: | ---: |
| 0 | 2.931608 ± 2.791394 | — | — |
| **1e-6** | **2.949592 ± 1.737246** | **+0.017983** | **1/3** |

Mean residual RMS was also slightly higher at the selected coefficient, with
lower residual only in seed 3002. The three-seed selection sample does not
establish held-out performance or a sharpness effect. Full per-seed outcomes,
optimizer work, and concurrency conditions are in the campaign README and
artifacts. The separate ten-seed evaluation has not started.

## Adaptive diffusion development

The [adaptive diffusion campaign](../output/burgers/nu_0p0031830989/alpha_0p1/README.md)
completed all **60 planned new runs** without reported execution failures:
four finite alpha values at five viscosities, each using development seeds
3000–3002. PACMANN with adaptive diffusion uses the PINN's local spatial
gradient to attenuate its noise; the [research context](research_context.md#adaptive-diffusion-development)
defines the formula and its rationale. The base sigma was frozen from each
viscosity's earlier sweep. Archived ordinary PACMANN and constant-diffusion
controls were reused, with matching scientific settings, reference fingerprints,
and recorded dependency versions.

Select independently at each viscosity by mean final global solution relative
L2 across all three seeds. Constant diffusion is eligible as alpha → infinity;
ordinary PACMANN is a comparison baseline. Residual error is assessed at the
solution-selected setting. The finite candidates were alpha = 0.1, 1, 10, 100;
no search expansion or new-seed evaluation was part of this initial selection.

Solution relative L2 uses the common 1,024-by-199 grid. Values below are
**mean ± sample SD in percent**. Lower-pair counts compare the selected strategy
against the same-seed constant-diffusion control, without dropping any seeds.

| ν | Selected strategy | Ordinary PACMANN L2 (%) | Constant diffusion L2 (%) | Selected L2 (%) | Lower solution error vs constant / 3 |
| --- | --- | ---: | ---: | ---: | ---: |
| [0.1](../output/burgers/nu_0p1/alpha_0p1/README.md) | Constant | 0.0177093 ± 0.00715926 | 0.00961106 ± 0.00186134 | 0.00961106 ± 0.00186134 | — |
| [π/100](../output/burgers/nu_0p031415927/alpha_0p1/README.md) | α = 10 | 0.013549 ± 0.0071748 | 0.0142509 ± 0.00391486 | 0.0119088 ± 0.00186732 | 2/3 |
| [0.01](../output/burgers/nu_0p01/alpha_0p1/README.md) | α = 100 | 0.0289837 ± 0.0112685 | 0.0262913 ± 0.00596281 | 0.0192932 ± 0.00675546 | 2/3 |
| [0.01/π](../output/burgers/nu_0p0031830989/alpha_0p1/README.md) | α = 1 | 0.140387 ± 0.0970043 | 0.0796273 ± 0.0464911 | 0.0686017 ± 0.0248522 | 1/3 |
| [0.001](../output/burgers/nu_0p001/alpha_0p1/README.md) | α = 10 | 41.759 ± 28.783 | 44.1667 ± 36.0829 | 41.0928 ± 16.218 | 1/3 |

PDE-residual RMS uses the independent 1,024-by-200 interior midpoint grid.
It is unnormalized; percentage changes below compare arithmetic means and are
relative changes, not percentage points. The strategy is the one selected above.

| ν | Constant residual RMS, mean ± sample SD | Selected residual RMS, mean ± sample SD | Change vs constant | Lower residual vs constant / 3 |
| --- | ---: | ---: | ---: | ---: |
| 0.1 | 0.000773829 ± 0.000180949 | 0.000773829 ± 0.000180949 | — | — |
| π/100 | 0.000968064 ± 0.000112133 | 0.00106115 ± 0.000313549 | +9.62% | 1/3 |
| 0.01 | 0.00173037 ± 0.000505739 | 0.00145826 ± 0.00012809 | -15.73% | 2/3 |
| 0.01/π | 0.00364778 ± 0.000266738 | 0.00476455 ± 0.00154972 | +30.62% | 0/3 |
| 0.001 | 2.94959 ± 1.73725 | 2.94578 ± 1.57457 | -0.13% | 1/3 |

Constant diffusion wins at ν = 0.1: none of the finite-alpha candidates lowers
its mean solution error. At π/100, alpha 10 lowers mean solution error by 16.4%
but raises mean residual RMS by 9.6%. At ν = 0.01, alpha 100 lowers mean solution
error by 26.6% and residual RMS by 15.7%, with lower errors in two of three paired
seeds for each metric. Alpha 100 is the upper finite boundary, so it is the best
tested setting, not an established optimum; constant diffusion was also tested
as the infinite-alpha endpoint. The approved rule does not expand automatically.

At ν = 0.01/π, alpha 1 lowers mean solution error by 13.8%, but this improvement
occurs in only one of three paired seeds; residual RMS rises by 30.6% and is
higher in all three seeds. At ν = 0.001, alpha 10 lowers mean solution error by
7.0% against constant diffusion but remains close to ordinary PACMANN, with
41.09% ± 16.22% error. Mean residual RMS changes by only -0.13%. These outcomes
do not demonstrate reliable recovery of the sharpest solution under this budget.

The retained activity counters provide an important qualification. At ν = 0.01,
the selected alpha 100 retained **99.987% of base noise amplitude on average**,
with no recorded point/substep at or below half base variance. The selected
alpha 10 settings at π/100 and 0.001 retained 99.623% and 99.586%, respectively;
alpha 1 at 0.01/π retained 91.024%. These means cover collocation point/substep
evaluations across all five Adam stages and three seeds, not a uniform measure
over physical space-time. The improvements from nearly constant noise do not
by themselves establish a benefit from substantial local suppression.

Successful execution does not imply an accurate solution. At ν = 0.01/π,
alpha 100, seed 3000 reached **69.8004% solution error** and residual RMS 4.69545;
its diagnostics show a displaced front. This outcome remains in the aggregate,
with no rerun or exclusion. Large errors at ν = 0.001 are likewise retained.

All 60 adaptive diffusion runs record source revision `4b64662` and used an
RTX 5090, with up to 15 concurrent workers; archived controls used an RTX 5070.
The [campaign protocol](../output/burgers/nu_0p0031830989/alpha_0p1/README.md#execution-conditions)
records the differing execution conditions. Wall times do not isolate adaptation
cost. The comparisons are three-seed development selections using historical
controls, not fresh-seed evidence of superiority. A benefit from spatial
localization also remains confounded with reducing total injected noise.
The sweep supports candidate selection but does not yet establish a reliable
adaptive diffusion advantage. Full per-seed outcomes and candidate aggregates
are in the linked campaign READMEs; configurations and numerical artifacts remain
the authoritative records.

## Bounded alpha refinement

All **96 new runs** completed: 72 screening runs and 24 finalist extensions.
Together with 36 matching archived outcomes, this provides six development
seeds for each of 18 candidates and ten for the two finalists per viscosity.
Selection uses mean final solution relative L2, with exact ties favoring larger
alpha. Residuals and variability do not select alpha. No new PACMANN or
constant-diffusion controls were run in this phase. The
[approved design](research_context.md#bounded-alpha-refinement) came from main
checkpoint `3966c3b`; new training records source `66034e7`.

### Six-seed screening

All candidates use seeds 3000–3005. Solution relative L2 is in percent; residual
RMS is unnormalized. Every aggregate retains every planned outcome.

| ν | α | Solution L2 (%), mean ± sample SD | Median L2 (%) | Mean residual RMS |
| --- | ---: | ---: | ---: | ---: |
| 0.01/π | 0.1 | 0.102388 ± 0.0845112 | 0.0734958 | 0.00419372 |
| 0.01/π | 0.5 | 0.0639504 ± 0.0248415 | 0.0565151 | 0.00374462 |
| 0.01/π | 1 | 0.131404 ± 0.15324 | 0.0784885 | 0.00444733 |
| 0.01/π | 3 | 0.0915939 ± 0.068489 | 0.0678927 | 0.00350415 |
| 0.01/π | 10 | 0.0774135 ± 0.0419497 | 0.0751211 | 0.00435067 |
| 0.01/π | 100 | 11.7128 ± 28.457 | 0.107054 | 0.785857 |
| 0.01 | 0.1 | 0.040041 ± 0.0157981 | 0.0384815 | 0.0015792 |
| 0.01 | 1 | 0.029171 ± 0.0122078 | 0.0274992 | 0.00153199 |
| 0.01 | 10 | 0.0224889 ± 0.00661004 | 0.0227024 | 0.00152748 |
| 0.01 | 20 | 0.0221343 ± 0.00730903 | 0.019337 | 0.00146776 |
| 0.01 | 50 | 0.0222563 ± 0.00896927 | 0.0204711 | 0.00138537 |
| 0.01 | 100 | 0.0189584 ± 0.00461865 | 0.0201658 | 0.00136599 |
| 0.001 | 0.1 | 54.7484 ± 16.9819 | 51.9309 | 5.2415 |
| 0.001 | 1 | 57.3116 ± 22.4244 | 64.8006 | 4.15927 |
| 0.001 | 5 | 61.2897 ± 22.0219 | 60.5021 | 6.21249 |
| 0.001 | 10 | 52.1903 ± 18.7726 | 50.456 | 4.5076 |
| 0.001 | 20 | 44.1673 ± 19.2338 | 44.3535 | 4.05328 |
| 0.001 | 100 | 60.155 ± 21.034 | 63.6646 | 5.69693 |

### Ten-seed finalists

The two lowest six-seed means per viscosity were extended with seeds
3006–3009. The following aggregates use all ten development seeds.

| ν | α | Solution L2 (%), mean ± sample SD | Median L2 (%) | Residual RMS, mean ± sample SD | Selected |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.01/π | 0.5 | 0.077799 ± 0.0362828 | 0.0724477 | 0.00430629 ± 0.00118082 | Yes |
| 0.01/π | 10 | 0.0925367 ± 0.0593394 | 0.0807971 | 0.0044491 ± 0.00151478 | — |
| 0.01 | 20 | 0.0227387 ± 0.00584572 | 0.0230059 | 0.0013328 ± 0.000294518 | Yes |
| 0.01 | 100 | 0.0229158 ± 0.00814031 | 0.0213488 | 0.00133439 ± 0.000225659 | — |
| 0.001 | 10 | 55.3996 ± 16.5374 | 52.9626 | 4.71422 ± 2.70077 | — |
| 0.001 | 20 | 41.4803 ± 26.1256 | 35.1461 | 3.75603 ± 2.04166 | Yes |

The selected settings are **alpha 0.5, sigma₀ = 1e-4 at ν = 0.01/π; alpha 20,
sigma₀ = 1e-3 at ν = 0.01; and alpha 20, sigma₀ = 1e-6 at ν = 0.001**.
At ν = 0.01, alpha 20 narrowly overtook alpha 100 after the extension; this
is the prescribed selection, not evidence of a clear separation between them.
At ν = 0.001, the selected ten-seed mean remains 41.4803% with sample SD
26.1256%; individual errors range from 5.17880% to 91.2664%. Successful
execution does not imply accurate recovery. The 69.8004% outcome at ν = 0.01/π,
alpha 100, seed 3000 remains included in its six-seed screening mean.

These are development selections, not full-evaluation results or a comparison
against newly replicated controls. Thirty frozen-setting runs on paired seeds
4000–4009 remain subsequent work. Prior inspection of those evaluation seeds
motivated refinement, limiting confirmation claims. The initial alpha 1 batch
at ν = 0.01/π remains retained. No controller change or further search expansion
is part of this round.

Execution used the same pinned stack on two RTX 5090 GPUs: one viscosity sweep
on one GPU, with the other two sweeps sharing the second. Alpha batches were
sequential within each sweep. Screening used three or six concurrent seeds per
batch; finalist extensions used four. Each worker retained one PyTorch and
BLAS/OpenMP thread. Shared hardware and varying concurrency preclude a direct
timing comparison with earlier RTX 5070 evaluations. Per-seed outcomes and
reproduction instructions are retained in the campaign READMEs; see the
[branch execution guide](../README.md#adaptive-diffusion-development).
