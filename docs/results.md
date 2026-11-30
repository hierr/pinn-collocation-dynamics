# Experimental results

This document consolidates accepted comparisons and brief interpretation.
Detailed validation and tuning artifacts remain on their respective branches;
full frozen-setting evaluation campaigns are retained on `main`.

## Generated Burgers reference validation

At viscosity `0.01/pi`, the generated N1024 solution was validated against the
original PACMANN reference over `[-1, 1] × [0, 0.99]`. Chebyshev barycentric
interpolation onto the original 256-point spatial grid and its 100 exact snapshot
times gave a reference disagreement of **0.000319% relative L2**.

Using the same final PACMANN models for seeds 2000–2002, replacing the original
reference with N1024 on that common grid changed the models' final relative L2
error scores by **less than 0.006% relative to the original scores**. This is a
change in measured model error, distinct from the reference-solution difference.
No retraining was needed. The check supports N1024 for this benchmark; it does
not certify absolute solver accuracy or other viscosities.

Evidence is retained on `dataset-validation`, commit `3a7b653`, in
`dataset_validation/` and `data/burgers_dataset/reference_comparison/`.
The latter includes the comparison READMEs, N512/N1024 solver comparisons,
three-model error table and figure, and unchanged source-model inputs.

## N1024 diffusion development selection

At `nu = 0.01/pi`, the controlled generated-reference sweep compared PACMANN
with diffusion scales `1e-5`, `1e-4`, `1e-3`, and `1e-2` over paired development
seeds 3000–3002. The minimum mean final solution relative L2 selected `sigma=1e-4`:
**0.07963%**, versus **0.14039%** for PACMANN without diffusion. Solution error
improved in two of three seeds. At that same selected sigma, mean independent
residual RMS was **0.003648**, versus **0.004322**, also improving in two seeds.

This is a development selection at one viscosity, not evidence of a general
diffusion benefit or a sharpness effect. DeepXDE's L-BFGS driver sometimes
exceeded the configured stage iteration and function-evaluation limits; shared
settings did not imply equal realized computation. The frozen evaluation below
assesses this selection on new seeds.

Detailed comparisons and artifacts remain on `hyperparameter-tuning`, source
commit [`7fffcb6`](https://github.com/hierr/pinn-collocation-dynamics/commit/7fffcb600c62208958d5681d1bcf3cf5a8618148).

## Frozen N1024 ten-seed evaluation

All five methods completed the frozen evaluation on paired seeds 4000–4009 at
`nu = 0.01/pi` using the generated N1024 reference. PACMANN runs used source
revision `9c3f022`; the other four methods used `e02098d`, as recorded in each
run's metadata. All 50 runs completed training and post-processing with finite
predictions. See the
[campaign protocol](../output/burgers/burgers_nu_0p0031830989_10seed/README.md),
[frozen configuration](../config/burgers_nu_0p0031830989_10seed.yaml), and
[per-method artifacts](../output/burgers/burgers_nu_0p0031830989_10seed/).

### Consolidated evaluation results

Primary summaries use every planned seed and report mean ± sample SD.
Solution relative L2 is expressed as percent; residual RMS is unnormalized.

| Method | Completed seeds | Solution L2 (%) | Trimmed solution L2 (%) | Residual RMS | Trimmed residual RMS | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Hammersley | 10/10 | 6.795 ± 20.087 | 0.4786 | 0.44446 ± 1.30908 | 0.03185 | 9420.8 ± 169.6 |
| Random resampling | 10/10 | 0.448 ± 0.333 | 0.4228 | 0.02008 ± 0.00953 | 0.01866 | 9009.7 ± 167.6 |
| RAD | 10/10 | 0.425 ± 1.095 | 0.0829 | 0.01489 ± 0.02724 | 0.00701 | 8928.1 ± 9.2 |
| PACMANN | 10/10 | 11.913 ± 25.053 | 6.9491 | 0.59393 ± 1.24336 | 0.36952 | 9024.4 ± 72.0 |
| PACMANN + diffusion | 10/10 | 12.729 ± 23.518 | 7.1840 | 0.77939 ± 1.55871 | 0.38434 | 9020.2 ± 50.8 |

The supplementary **10% trimmed mean** removes one lowest and one highest value
for each method and error metric independently, then averages the remaining
eight values. It describes sensitivity to extreme outcomes; it does not replace
the full ten-seed summaries or remove seeds from paired comparisons. This
supplementary analysis was specified after inspecting the PACMANN evaluation
outcomes.

For PACMANN, eight seeds have solution L2 errors between **0.03719% and
0.16567%**. Seeds 4002 and 4006 have much larger errors, **55.09497% and
63.50343%**, with residual RMS **2.925526 and 2.980313**, respectively. Their
predictions are finite, and
relative L2 recomputed directly from the saved prediction arrays matches the
recorded metrics. These completed, large-error outcomes remain in the primary
summary. Removing one extreme at each end still retains seed 4002, so the trimmed
means also reflect a large-error outcome.

Other means are also sensitive to large-error outcomes. Fixed Hammersley's
seed 4006 has solution L2 **63.96177%**. Diffusion seeds 4002, 4004, and 4006
have **69.78852%, 21.12525%, and 35.79689%**, respectively. RAD's seed 4006
has **3.53848%**, while its other nine errors are below 0.18%. All these
outcomes are retained.

Exploratory inspection of saved optimizer-stage checkpoints showed that some
large-error outcomes followed earlier accurate solutions. PACMANN seed 4002
deteriorated from 0.209% relative L2 after phase 2 to 55.095% finally; diffusion
seed 4004 deteriorated from 0.129% to 21.125%. Their predictions developed
displaced steep fronts, accompanied by large discrepancies between sampled and
independent PDE residuals. Fixed Hammersley seed 4006 was already inaccurate at
the first saved stage. These observations identify distinct failure trajectories
but do not establish their causes.

See the exploratory transition figures for
[PACMANN seed 4002](../output/burgers/burgers_nu_0p0031830989_10seed/diagnostics/pacmann_adam_4002_transition.png)
and
[diffusion seed 4004](../output/burgers/burgers_nu_0p0031830989_10seed/diagnostics/pacmann_diffusion_4004_transition.png),
with [reproduction instructions](../output/burgers/burgers_nu_0p0031830989_10seed/README.md#exploratory-checkpoint-diagnostics).

### Paired method contrasts

Each entry is the paired difference `first method − second method`, reported as
mean ± sample SD over the ten seeds. Solution differences are percentage points;
residual differences are in residual RMS units. Negative differences favor the
first method. Counts are improved / tied / worse for the first method.

| Contrast | Solution L2 difference (pp) | Improved / tied / worse | Residual RMS difference | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| PACMANN + diffusion − PACMANN | +0.816 ± 12.564 | 4 / 0 / 6 | +0.18546 ± 0.66831 | 4 / 0 / 6 |
| RAD − Fixed Hammersley | −6.370 ± 18.994 | 10 / 0 / 0 | −0.42957 ± 1.28241 | 10 / 0 / 0 |
| PACMANN − Fixed Hammersley | +5.118 ± 17.411 | 9 / 0 / 1 | +0.14947 ± 1.03195 | 9 / 0 / 1 |
| PACMANN + diffusion − Fixed Hammersley | +5.934 ± 25.097 | 8 / 0 / 2 | +0.33493 ± 1.67020 | 8 / 0 / 2 |
| RAD − Random resampling | −0.023 ± 0.978 | 8 / 0 / 2 | −0.00519 ± 0.02690 | 8 / 0 / 2 |
| PACMANN − Random resampling | +11.465 ± 24.998 | 8 / 0 / 2 | +0.57385 ± 1.24374 | 8 / 0 / 2 |
| PACMANN + diffusion − Random resampling | +12.281 ± 23.540 | 6 / 0 / 4 | +0.75931 ± 1.56087 | 7 / 0 / 3 |

On the held-out seeds, the selected diffusion setting did not improve over
PACMANN on average: solution L2 was higher by 0.816 percentage points and
residual RMS by 0.18546, with diffusion lower in four of ten paired runs on each
metric. This does not support a reproducible diffusion benefit at this setting;
the wide paired spread also cautions against treating the mean difference as a
stable effect. RAD had lower errors than fixed Hammersley in all ten paired
runs. Compared with random resampling, RAD improved both metrics in eight of ten
paired runs, but its mean errors were close (solution L2 0.425% vs 0.448%;
residual RMS 0.0149 vs 0.0201), with substantial paired variability.

Mean differences and win counts describe different aspects of performance.
PACMANN improves over fixed Hammersley in nine paired seeds on both metrics,
yet has worse mean errors because the unfavorable outcome outweighs those
improvements. The large-error outcomes must be considered alongside the paired
counts when interpreting method rankings.

### Computation and scope

Every run executed 35,000 network Adam steps. Total L-BFGS iterations and
function evaluations per run are reported below as mean ± sample SD. Actual
work differs despite shared configured limits; the retained DeepXDE driver can
exceed those limits.

| Method | L-BFGS iterations | L-BFGS function evaluations |
| --- | ---: | ---: |
| Fixed Hammersley | 15799.1 ± 473.3 | 21997.6 ± 2282.1 |
| Random resampling | 15696.8 ± 464.7 | 19542.0 ± 2015.9 |
| RAD | 15000.0 ± 0.0 | 16402.3 ± 127.8 |
| PACMANN | 15318.0 ± 397.1 | 17367.1 ± 1224.6 |
| PACMANN + diffusion | 15218.9 ± 363.6 | 17088.7 ± 1268.8 |

Timing reflects up to ten concurrent seeds on one RTX 5070, including competition
with other workers performing final evaluation. Compare it only with method
batches run under the same execution conditions, separately from serial tuning
timings. Diffusion used a development-selected sigma; the other samplers retained
upstream settings. These results describe this viscosity and tuning policy;
they do not establish a sharpness-dependent advantage. The selected diffusion
setting applies only at `nu = 0.01/pi`; other viscosities require their own
reference checks and development tuning. See the
[study plan](research_context.md).

## Diffusion development selection at nu 0.01

The separate sweep at **ν = 0.01** completed all 15 planned runs: ordinary
PACMANN and positive sigmas `1e-5`, `1e-4`, `1e-3`, and `1e-2`, each on paired
development seeds 3000–3002. No numerical failures occurred. Select **sigma =
1e-3** by the lowest mean final solution relative L2 among positive candidates;
this interior winner requires no search expansion. Ordinary PACMANN is the
comparison baseline only. Residual error uses that same solution-selected sigma.

| Setting | Solution relative L2, mean ± sample SD (%) | PDE-residual RMS, mean ± sample SD |
| --- | ---: | ---: |
| PACMANN | 0.0289837 ± 0.0112685 | 0.00187201 ± 0.0000839024 |
| PACMANN + diffusion, sigma 1e-3 | 0.0262913 ± 0.00596281 | 0.00173037 ± 0.000505739 |

On these development seeds, mean solution error is 9.29% lower and mean residual
RMS is 7.57% lower, each improving in two of three paired seeds. These are
selection-set observations, not evidence of a held-out benefit or a sharpness
effect. The generated reference passed structural checks without independent
accuracy certification at this viscosity. The completed ten-seed evaluation is
reported below.

Accepted source: `hyperparameter-tuning` commit `2baa9dd`. Full per-seed results,
the shared protocol, and execution conditions remain in that commit's
`output/burgers/burgers_nu_0p01_sigma_0/README.md`, with all five candidate
campaigns retained on the tuning branch. See the
[study context](research_context.md#reference-validation-and-current-evidence).

## Frozen evaluation at nu 0.01

The frozen evaluation completed all five methods on paired seeds 4000–4009,
using the generated N1024 reference at viscosity `nu = 0.01`. The three
sampling baselines record source revision `c615f04`; PACMANN-Adam and diffusion
record `6582fa7`. Training and scoring source and frozen configuration were
unchanged between those revisions. All 50 runs completed with finite
predictions and no numerical failures. Independent CPU evaluation reproduced
the saved error metrics for all runs, including all 20 PACMANN checkpoints
completed in this phase. See the
[campaign protocol and per-seed results](../output/burgers/burgers_nu_0p01_10seed/README.md)
and [configuration](../config/burgers_nu_0p01_10seed.yaml).

Primary summaries use all ten seeds and report mean ± sample SD. Solution
relative L2 is expressed as a percentage; residual RMS is unnormalized.
Supplementary trimmed means remove one minimum and one maximum separately for
each metric, averaging the remaining eight values. Paired comparisons retain
all ten seeds.

| Method | Completed seeds | Solution L2 (%) | Trimmed solution L2 (%) | Residual RMS | Trimmed residual RMS | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Hammersley | 10/10 | 0.0115567 ± 0.00282369 | 0.0115932 | 0.000916508 ± 0.000128360 | 0.000904519 | 9945.9 ± 127.4 |
| Random resampling | 10/10 | 0.0194975 ± 0.00456948 | 0.0183627 | 0.00120614 ± 0.000175615 | 0.00121857 | 10006.1 ± 112.7 |
| RAD | 10/10 | 0.0172366 ± 0.00431413 | 0.0169540 | 0.000890220 ± 0.0000939736 | 0.000876878 | 9355.7 ± 125.7 |
| PACMANN without diffusion | 10/10 | 0.0324404 ± 0.0130586 | 0.0308782 | 0.00180119 ± 0.000268183 | 0.00175898 | 10170.3 ± 74.3 |
| PACMANN with diffusion, sigma 1e-3 | 10/10 | 0.0257280 ± 0.00785700 | 0.0254398 | 0.00157095 ± 0.000398408 | 0.00157040 | 10278.8 ± 81.1 |

For PACMANN with diffusion minus PACMANN without diffusion, the mean paired
solution L2 difference was **-0.006712 percentage points ± 0.016198**; diffusion
had lower solution error in seven of ten seeds. The mean paired residual RMS
difference was **-0.00023024 ± 0.00037751**, lower in nine of ten seeds.
Negative differences favor diffusion. These are observations for the selected
setting and one viscosity, not a general or sharpness-dependent benefit.

Every run performed 35,000 Adam iterations. Actual L-BFGS work and function
evaluations vary under the retained DeepXDE driver, which can exceed configured
stage limits.

| Method | L-BFGS iterations per seed, mean ± sample SD | L-BFGS function evaluations per seed, mean ± sample SD |
| --- | ---: | ---: |
| Fixed Hammersley | 16322.7 ± 348.6 | 25513.6 ± 1698.4 |
| Random resampling | 16603.6 ± 342.7 | 25799.7 ± 1379.3 |
| RAD | 15735.5 ± 506.9 | 19807.0 ± 1944.8 |
| PACMANN without diffusion | 16344.8 ± 276.0 | 24786.2 ± 904.8 |
| PACMANN with diffusion | 16325.0 ± 476.6 | 25666.4 ± 882.2 |

Training times reflect ten concurrent seeds sharing one RTX 5070; compilation
is included and final evaluation is excluded. These timings are not comparable
to the three-way-concurrent development runs. The three baseline samplers retain
upstream settings while the positive diffusion scale was selected on separate
development seeds. The generated reference passed structural and loader checks,
without independent numerical-accuracy certification at this viscosity. These
results do not resolve sharpness-dependent effects; the selected sigma is
specific to this viscosity and protocol. See the
[study plan](research_context.md).

## Diffusion development selection at nu 0.1

The [nu = 0.1 tuning sweep](https://github.com/hierr/pinn-collocation-dynamics/commit/1968b350a5d44adc9180782406357c2c8763be92)
completed 21 runs on development seeds 3000–3002, including one approved
lower-boundary expansion. It selected positive `sigma = 1e-5` by the lowest
mean final solution relative L2; sigma zero was a comparison baseline only.
The selected positive value is interior among tested candidates. Mean solution
relative L2 was 0.00961106 ± 0.00186134%, compared with 0.0177093 ± 0.00715926%
for ordinary PACMANN. The paired difference was -0.00809823 ± 0.00529978
percentage points, lower in all three seeds. At the same selected sigma, mean
residual RMS was 0.000773829 ± 0.000180949, compared with 0.00115176 ±
0.000400647 for the baseline; the paired difference was -0.000377936 ±
0.000237073, lower in all three seeds. These three-seed development results do
not establish held-out performance or a general diffusion benefit.

The archived training used source commit
[`0948ad9`](https://github.com/hierr/pinn-collocation-dynamics/commit/0948ad936fb32502c19f0b174572866799ca1285).
The frozen five-method evaluation uses seeds 4000–4009 and the separate N1024
reference; see its [configuration](../config/burgers_nu_0p1_10seed.yaml) and
[campaign protocol](../output/burgers/burgers_nu_0p1_10seed/README.md). The
reference passed structural and loader checks but has no independent numerical-
accuracy certification at this viscosity.

## Frozen evaluation at nu 0.1

The [frozen five-method evaluation](../output/burgers/burgers_nu_0p1_10seed/README.md)
completed all 50 runs on paired seeds 4000–4009, using the generated N1024
reference at viscosity **nu = 0.1** and the development-selected **sigma =
1e-5**. Every run records source revision `e261b37`. The reference passed
structural and loader checks, but it has no independent numerical-accuracy
certification at this viscosity. All runs completed with finite saved outcomes
and no numerical failures. Independent CPU checkpoint evaluation reproduced
the five saved error metrics for every run.

Primary summaries use all ten seeds and report mean ± sample SD. Solution
relative L2 is expressed as percent, residual RMS is unnormalized, and training
time includes compilation and optimizer work but excludes final evaluation.
The supplementary 10% trimmed means remove the minimum and maximum independently
for each error metric and average the remaining eight seeds.

| Method | Completed seeds | Solution L2 (%) | Trimmed solution L2 (%) | Residual RMS | Trimmed residual RMS | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Hammersley | 10/10 | 0.0141698 ± 0.0036669 | 0.0140509 | 0.000644720 ± 0.000161940 | 0.000622642 | 9741.4 ± 106.3 |
| Random resampling | 10/10 | 0.0124963 ± 0.0035691 | 0.0124078 | 0.000655814 ± 0.000100990 | 0.000647543 | 9876.2 ± 127.7 |
| RAD | 10/10 | 0.0135256 ± 0.0031563 | 0.0135410 | 0.000541087 ± 0.000065500 | 0.000533121 | 10025.0 ± 189.7 |
| PACMANN | 10/10 | 0.0158011 ± 0.0026410 | 0.0158341 | 0.000906068 ± 0.000145750 | 0.000885028 | 10134.9 ± 132.5 |
| PACMANN + diffusion, sigma 1e-5 | 10/10 | 0.0146387 ± 0.0043371 | 0.0142006 | 0.000806642 ± 0.000118780 | 0.000796086 | 10036.5 ± 344.0 |

Each paired contrast is the first method minus the second over all ten seeds.
Solution differences are percentage points; residual differences retain
residual RMS units. Negative differences favor the first method. Counts are
improved / tied / worse for that first method.

| Contrast | Solution difference (pp), mean ± sample SD | Improved / tied / worse | Residual difference, mean ± sample SD | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| PACMANN + diffusion − PACMANN | -0.00116244 ± 0.00372667 | 7 / 0 / 3 | -0.0000994261 ± 0.0001731714 | 7 / 0 / 3 |
| RAD − Fixed Hammersley | -0.00064418 ± 0.00376597 | 6 / 0 / 4 | -0.0001036325 ± 0.0001927985 | 7 / 0 / 3 |
| PACMANN − Fixed Hammersley | +0.00163130 ± 0.00538301 | 4 / 0 / 6 | +0.0002613481 ± 0.0001941871 | 1 / 0 / 9 |
| PACMANN + diffusion − Fixed Hammersley | +0.00046886 ± 0.00585162 | 5 / 0 / 5 | +0.0001619220 ± 0.0002387009 | 2 / 0 / 8 |
| RAD − Random resampling | +0.00102937 ± 0.00409004 | 4 / 0 / 6 | -0.0001147264 ± 0.0001145805 | 9 / 0 / 1 |
| PACMANN − Random resampling | +0.00330485 ± 0.00448874 | 2 / 0 / 8 | +0.0002502542 ± 0.0001791322 | 1 / 0 / 9 |
| PACMANN + diffusion − Random resampling | +0.00214241 ± 0.00584420 | 6 / 0 / 4 | +0.0001508281 ± 0.0001553290 | 1 / 0 / 9 |

On these held-out seeds, the selected diffusion setting had lower mean solution
and residual errors than PACMANN without diffusion, with improvements in seven
of ten pairs for both metrics. The paired spreads are wider than the mean
differences, so this comparison does not establish a general diffusion benefit.
Random resampling had the lowest mean solution error, while RAD had the lowest
mean residual RMS. Compared with random resampling, RAD had a slightly higher
mean solution error and lower residual RMS, with the latter lower in nine of
ten paired runs.

Every run performed 35,000 Adam steps. Mean ± sample SD observed L-BFGS work
and function evaluations per seed were:

| Method | L-BFGS iterations | L-BFGS function evaluations |
| --- | ---: | ---: |
| Fixed Hammersley | 16713.6 ± 721.2 | 24811.4 ± 2490.6 |
| Random resampling | 16363.6 ± 720.8 | 25333.2 ± 1514.8 |
| RAD | 16737.6 ± 660.3 | 24161.7 ± 2714.4 |
| PACMANN | 16557.8 ± 481.8 | 25087.1 ± 2712.2 |
| PACMANN + diffusion | 17181.9 ± 494.0 | 25184.1 ± 1485.6 |

Training times reflect ten concurrent seeds sharing one RTX 5070 using
float64, with one numerical CPU thread per worker. Method batches ran
sequentially. These timings should be compared only with runs under the same
concurrency conditions. The result is specific to this generated reference,
viscosity, and per-viscosity tuning policy; it does not isolate a sharpness
effect. See the [study context](research_context.md).

## Diffusion selection at pi/100

The [π/100 tuning sweep](https://github.com/hierr/pinn-collocation-dynamics/commit/e089cb9d02def773fa16b9811e2f2f6ee5c59a7c)
completed all 15 initial-grid runs and selected **sigma = 1e-4**, the positive
candidate with the lowest mean final solution relative L2. This value is
interior among the four tested positive settings, so no expansion was required.
Sigma zero was a comparison baseline only, although its mean solution error
(0.0135490%) was lower than the selected positive value (0.0142509%). The
paired solution difference was +0.000701916 percentage points, with lower
error in one of three seeds. At sigma 1e-4, mean residual RMS was 0.000968064
versus 0.000959376 at sigma zero; the paired residual difference was
+0.00000868754, with lower residual in one of three seeds. Residual did not
select a separate value. These three-seed development outcomes do not establish
held-out performance or a general diffusion benefit.

The tuning artifacts record training source revision
[`cb6c6e8`](https://github.com/hierr/pinn-collocation-dynamics/commit/cb6c6e85642b82a70ce9e64013b74cd5633788ff).
The selected setting is frozen for the separate ten-seed evaluation on seeds
4000–4009; see its [configuration](../config/burgers_nu_0p031415927_10seed.yaml)
and [campaign protocol](../output/burgers/burgers_nu_0p031415927_10seed/README.md).
The restored reference passed structural and loader checks but has no
independent numerical-accuracy certification at this viscosity.

## Frozen evaluation at pi/100

The [five-method evaluation](../output/burgers/burgers_nu_0p031415927_10seed/README.md)
completed all 50 planned runs on paired seeds 4000–4009 at **nu = pi/100**
(approximately 0.031416), with frozen **sigma = 1e-4**. All runs record
source revision `09b380e`, the same pinned environment, CUDA execution, and
the configured N1024 reference fingerprint. Saved outcomes are finite, with
no recorded numerical failures. Independent CPU evaluation of every final
checkpoint reproduced the five saved error metrics. Initial point designs
match across methods, constraints stay fixed, and physics points do not move
during L-BFGS. The reference has no independent numerical-accuracy certification
at this viscosity.

Primary summaries use all ten seeds and report mean ± sample SD. Solution L2
is percent; residual RMS is unnormalized. Supplementary 10% trimmed means
remove one minimum and one maximum independently for each error metric.

| Method | Completed seeds | Solution L2 (%) | Trimmed solution L2 (%) | Residual RMS | Trimmed residual RMS | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Hammersley | 10/10 | 0.0096267 ± 0.0027322 | 0.0096418 | 0.000676303 ± 0.000093294 | 0.000676085 | 10280.5 ± 62.8 |
| Random resampling | 10/10 | 0.0115675 ± 0.0034111 | 0.0115390 | 0.000767601 ± 0.000143477 | 0.000758348 | 10124.7 ± 56.6 |
| RAD | 10/10 | 0.0115145 ± 0.0018647 | 0.0115063 | 0.000682291 ± 0.000117920 | 0.000693719 | 10364.9 ± 217.5 |
| PACMANN | 10/10 | 0.0167485 ± 0.0047115 | 0.0161800 | 0.001114322 ± 0.000202999 | 0.001106621 | 10623.0 ± 121.3 |
| PACMANN + diffusion, sigma 1e-4 | 10/10 | 0.0158724 ± 0.0044469 | 0.0156874 | 0.001132372 ± 0.000241172 | 0.001104242 | 10617.1 ± 102.8 |

Paired differences are the first method minus the second over the same ten
seeds. Solution differences are percentage points; residual differences are
in residual RMS units. Negative differences favor the first method. Counts
are improved / tied / worse; no seeds are removed from these comparisons.

| Contrast | Solution difference (pp), mean ± sample SD | Improved / tied / worse | Residual difference, mean ± sample SD | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| PACMANN + diffusion − PACMANN | -0.00087609 ± 0.00280704 | 7 / 0 / 3 | +0.0000180498 ± 0.0002006116 | 5 / 0 / 5 |
| RAD − Fixed Hammersley | +0.00188772 ± 0.00346704 | 2 / 0 / 8 | +0.0000059875 ± 0.0001822173 | 5 / 0 / 5 |
| PACMANN − Fixed Hammersley | +0.00712177 ± 0.00534495 | 1 / 0 / 9 | +0.0004380187 ± 0.0002499726 | 0 / 0 / 10 |
| PACMANN + diffusion − Fixed Hammersley | +0.00624568 ± 0.00520237 | 0 / 0 / 10 | +0.0004560685 ± 0.0002412814 | 0 / 0 / 10 |
| RAD − Random resampling | -0.00005308 ± 0.00286948 | 4 / 0 / 6 | -0.0000853101 ± 0.0001164004 | 8 / 0 / 2 |
| PACMANN − Random resampling | +0.00518096 ± 0.00536231 | 1 / 0 / 9 | +0.0003467212 ± 0.0002214248 | 0 / 0 / 10 |
| PACMANN + diffusion − Random resampling | +0.00430488 ± 0.00606849 | 2 / 0 / 8 | +0.0003647710 ± 0.0002776425 | 1 / 0 / 9 |

Fixed Hammersley has the lowest mean solution error and residual RMS. RAD's
mean residual is close to fixed Hammersley's and lower than random resampling's,
with lower residual in eight of ten pairs against random resampling. Both
PACMANN variants have higher residual RMS than fixed Hammersley in every seed.
All final solution errors lie between 0.00537% and 0.02644%.

Diffusion lowers PACMANN's mean solution L2 from 0.0167485% to 0.0158724%,
with lower error in seven of ten pairs. Mean residual RMS instead rises from
0.00111432 to 0.00113237, with lower residual in five of ten pairs. The paired
spread exceeds each mean difference. The tested seed batch shows a modest mean
solution-error reduction, without a consistent improvement across both metrics
or an advantage over fixed Hammersley.

Every run used 35,000 Adam steps. Observed L-BFGS work per seed is mean ± sample
SD; actual work varies despite shared configured limits.

| Method | L-BFGS iterations | L-BFGS function evaluations |
| --- | ---: | ---: |
| Fixed Hammersley | 16878.8 ± 350.3 | 27223.0 ± 1997.6 |
| Random resampling | 16888.1 ± 422.0 | 26128.7 ± 2015.8 |
| RAD | 16774.5 ± 735.4 | 26630.4 ± 3128.2 |
| PACMANN | 17223.9 ± 391.2 | 27478.0 ± 1613.3 |
| PACMANN + diffusion | 16971.7 ± 465.9 | 27752.0 ± 1186.1 |

Training times reflect ten concurrent seeds sharing one RTX 5070 (12 GB),
float64, and one numerical CPU thread per worker. Method batches run
sequentially; timings include compilation and training and exclude final
evaluation. These results concern a generated reference at one viscosity after
per-viscosity diffusion tuning. They do not isolate sharpness as the cause of
method differences. This campaign is included in the cross-regime comparison
below.

## Comparison across five Burgers regimes

This post hoc comparison retains all 250 original final models from the campaigns
at `nu = 0.1`, `pi/100`, `0.01`, `0.01/pi`, and `0.001`. The
[analysis script](../scripts/analysis/burgers_regime_comparison.py), originally
transferred from `analysis` commit `2f8af94`, now includes the 30 refined adaptive
diffusion runs: alpha 20 at `0.01` and `0.001`, and alpha 0.5 at `0.01/pi`.
The latter has its own campaign and replaces the initial alpha 1 batch only
in the current cross-regime figures. Those earlier ten runs remain retained
and reported separately below. The figures show 280 distinct trained models.
At `nu = 0.1`, the adaptive procedure selected the constant-diffusion endpoint;
its plotted values reuse the same ten outcomes and are explicitly labelled.
Adaptive diffusion at `pi/100` was excluded from this extension and is marked
as missing. No missing values are fabricated or bridged across unobserved cases.

Solution scores recomputed from saved predictions match archived final scores;
residual RMS values are the archived independent-grid evaluations. Figure
production requires no new training or inference. All planned seeds remain,
including large-error outcomes. The [refined evaluation](#refined-adaptive-diffusion-evaluation)
was motivated by previously inspected outcomes and is not untouched confirmation.

**Initial alpha 1 follow-up, retained separately.** At `nu = 0.01/pi`, its mean
solution error was 19.2108% and mean residual RMS 1.30777, versus 12.7292% and
0.77939 for constant diffusion. It had lower errors in five of ten pairs for
each metric, but worse means; median solution error was also higher (0.15876%
versus 0.11632%). These results did not support an overall improvement at that
setting. The current plots use the subsequently frozen alpha 0.5 setting;
the paired effect panels compare it directly with PACMANN and constant diffusion.

A post hoc [checkpoint attenuation diagnostic](../output/burgers/burgers_nu_0p0031830989_10seed/diagnostics/adaptive_diffusion_attenuation.png)
contrasts selected seeds 4002 and 4007 across the phase-3 L-BFGS, phase-4 Adam,
and phase-4 L-BFGS endpoints. Attenuation tracks the predicted front, including
a displaced front in seed 4007. These selected examples identify a localization
limitation of the predicted-gradient sensor; they do not establish what initiated
the displacement or whether diffusion caused it. The maps reconstruct controller
responses at saved weights, not the historical substep noise; no diffusion
operates during L-BFGS.

![Final solution and residual errors for every planned seed](figures/burgers_regime_comparison/final_errors.png)

Full-seed arithmetic means remain the primary summaries. The lowest observed
means are listed below; these rankings do not imply statistical significance.
Per-method means, sample SDs, and trimmed means remain in the campaign sections.

| Viscosity | Lowest mean solution L2: method | Solution L2 (%) | Lowest mean residual RMS: method | Residual RMS |
| --- | --- | ---: | --- | ---: |
| 0.1 | Random resampling | 0.01250 | RAD | 0.0005411 |
| pi/100 | Fixed Hammersley | 0.009627 | Fixed Hammersley | 0.0006763 |
| 0.01 | Fixed Hammersley | 0.01156 | RAD | 0.0008902 |
| 0.01/pi | PACMANN + adaptive diffusion | 0.09040 | PACMANN + adaptive diffusion | 0.004860 |
| 0.001 | Random resampling | 42.213 | Random resampling | 2.88177 |

At `nu=0.01/pi`, PACMANN has the lowest median solution error (0.05659%,
compared with RAD's 0.06642%), but large errors lift its mean to 11.913%.
The distinction between typical accuracy and unfavorable outcomes is retained
rather than resolved by discarding seeds. At `nu=0.001`, all six methods have
large mean and median solution errors: method medians range from 36.009% to
61.535%. Random resampling has the lowest mean and median on both metrics.
The favorable typical PACMANN outcome at `nu=0.01/pi` does not extend to this
sharper case under the same training budget.

The intermediate `pi/100` case has small errors, like its neighboring `0.1` and
`0.01` cases, and does not reveal a PACMANN advantage. It remains part of the
complete analysis. The presentation currently selects the other four cases for
readability; inclusion of `pi/100` in its main result slides is deferred.

The [paired baseline comparisons](figures/burgers_regime_comparison/baseline_ratios.png)
divide each method's error by its baseline's error for the same seed and
viscosity. They show lower median ratios for RAD and PACMANN at `nu=0.01/pi`,
with occasional large unfavorable ratios. At `nu=0.001`, neither has a median
ratio below one against random resampling on either metric. The advantage is
not consistent across the five viscosities. Connecting median lines are descriptive;
viscosity cases are categorical and are not pooled as independent replications.
Labels use the reference-only peak gradient `G` defined in
[regime characterization](research_context.md#reference-characterization-and-regime-coverage).

The [diffusion comparison](figures/burgers_regime_comparison/diffusion_ratios.png)
isolates diffusion versus ordinary PACMANN at the frozen per-viscosity sigma.
These are medians of same-seed ratios, not ratios of method medians:

| Viscosity | Median solution ratio | Median residual ratio | Lower solution / residual errors |
| --- | ---: | ---: | --- |
| 0.1 | 0.985 | 0.913 | 7/10; 7/10 |
| pi/100 | 0.962 | 1.025 | 7/10; 5/10 |
| 0.01 | 0.869 | 0.886 | 7/10; 9/10 |
| 0.01/pi | 1.036 | 1.277 | 4/10; 4/10 |
| 0.001 | 1.248 | 1.326 | 4/10; 2/10 |

Diffusion lowers both mean errors relative to PACMANN at `nu=0.1` and `0.01`,
lowers mean solution error but raises mean residual RMS at `pi/100`, and raises
both means at `0.01/pi` and `0.001`. This does not establish a general benefit
or make diffusion the method with the lowest mean error in any tested case.

### Exploratory temporal evidence at nu 0.01/pi

The [physical-time profiles](figures/burgers_regime_comparison/solution_error_over_time.png)
show mean and median solution errors of the final models over the PDE time
coordinate. At `nu = 0.01/pi`, PACMANN's typical accuracy improves relative to
the sampling baselines as the solution develops a steep front. Selected times
illustrate the pattern; they were inspected after observing the curves and do
not define a pre-specified evaluation window:

| Physical time | PACMANN median solution L2 (%) | Fixed Hammersley median solution L2 (%) | PACMANN lower than fixed Hammersley |
| --- | ---: | ---: | ---: |
| 0.25 | 0.0461 | 0.0281 | 3/10 seeds |
| 0.75 | 0.0705 | 0.7718 | 9/10 seeds |
| 0.99 | 0.0970 | 0.8867 | 9/10 seeds |

Against random resampling, PACMANN has lower solution error in seven of ten
paired seeds at `t = 0.75` and eight at `t = 0.99`. Reference maximum spatial
gradients at `t = 0.25`, `0.75`, and `0.99` are approximately 12.8, 119.1,
and 85.1. The gradient peaks at approximately 151.9 near `t = 0.51`, then
decreases while the front remains steep. Later times therefore represent a
developed steep-front regime, rather than continuously increasing sharpness.

This is exploratory evidence consistent with a regime-dependent benefit in
typical PACMANN accuracy. Robustness remains a separate finding: large-error
outcomes keep its later-time mean and global mean solution errors high. The
median ordering also does not imply paired superiority over every method:
at `t = 0.99`, PACMANN's median is lower than RAD's (0.0970% versus 0.1101%),
but PACMANN has lower error in only three of ten same-seed comparisons.
This observation does not establish a diffusion benefit.

The extension to `nu=0.001` does not reproduce that favorable median pattern.
All methods have appreciable errors already at `t=0` (method medians
3.31%–10.96%); by `t=0.75`, median errors range from 54.85% to 92.61%.
Both mean and median profiles are large, so the outcome is not explained by a
few unfavorable seeds alone. The dotted lines mark each reference's maximum
gradient time, not a detected onset of front formation. These observations
bound the conditional finding at `nu=0.01/pi`; they do not diagnose why the
sharper case is difficult.

Each time-slice score covers the whole spatial domain. It cannot establish
that the improvement occurs specifically inside the front, or that solution
sharpness caused it. These are physical-time profiles of final models, not
training trajectories. Each relative error uses the reference norm at that
time, which changes as the solution decays; the derived table also provides
absolute RMSE. Reference accuracy, per-viscosity tuning, and changes in solution
amplitude and evolution limit the interpretation. Spatially localized error
analysis is motivated by this observation but has not been performed here;
see the [research direction](research_context.md#motivation-for-spatially-localized-evaluation).

### Reproduction

Reproduce the four figures and five derived CSV tables from the repository root
with the [documented environment](../README.md#setup-and-execution):

```sh
venv/bin/python -m scripts.analysis.burgers_regime_comparison
```

Full five-viscosity figures go to `docs/figures/burgers_regime_comparison/`.
The same script writes four-viscosity selections to
`docs/figures/burgers_regime_comparison/four_regimes/`, omitting only `pi/100`.
The preceding presentation retains its figure copies as a snapshot. Focused
`nu = 0.01/pi` temporal views, with the original five methods and with the refined
adaptive method, go to `docs/figures/burgers_adaptive_diffusion/`.
All figure sets are tracked. Regenerable
tables go to the ignored `output/burgers/regime_comparison/`.
`final_metrics.csv` and `final_summary.csv`
contain the individual scores and aggregates; `paired_seed_ratios.csv` and
`paired_summary.csv` retain the same-seed contrasts; `physical_time_errors.csv`
contains per-time relative L2 (%) and absolute RMSE. Solution differences in
the paired summary are percentage points; residual differences retain RMS units.
The individual tables record `source_run` and `reused_outcome` to identify the
reused endpoint; `final_metrics.csv` also retains each source training revision.
Reused rows are representations of existing outcomes, not independent models.

## Diffusion selection at nu 0.001

The completed development campaign on `hyperparameter-tuning` is retained at
checkpoint `56ea078665bb85d73a5d02f26b83b366df7ca570`, under
`output/burgers/nu_0p001/sigma_*/`. All 21 runs completed: ordinary PACMANN and
six positive coefficients, each on paired development seeds 3000–3002.
The initial lower-boundary winner triggered one approved expansion to `1e-7`
and `1e-6`. The interior positive winner is **sigma = 1e-6**; no further
expansion is required. All 21 restored final checkpoints reproduced saved
predictions and the five solution, residual, and constraint error metrics.

The selected coefficient has the lowest arithmetic mean final solution error
among positive candidates; sigma zero is a comparison baseline only. At that
setting, solution relative L2 values were 78.27303%, 47.83910%, and 6.38810%.
Only seed 3002 improves over ordinary PACMANN on solution and residual error.

| Setting | Final solution relative L2, mean ± sample SD (%) | Final PDE-residual RMS, mean ± sample SD |
| --- | ---: | ---: |
| PACMANN, sigma 0 | 41.75898 ± 28.78297 | 2.931608 ± 2.791394 |
| PACMANN + diffusion, **sigma 1e-6** | **44.16674 ± 36.08290** | **2.949592 ± 1.737246** |

The paired mean solution change is +2.40776 percentage points (sample SD
64.74006); residual-RMS change is +0.017983 (sample SD 4.489610). Both means
are higher at the selected coefficient. Large errors and variability under
the fixed training budget remain valid development outcomes; these selection
results do not establish a held-out diffusion benefit or a sharpness effect.

The unchanged N4096 reference has N2048–N4096 solution disagreement of
0.00964855% relative L2, without an absolute error bound or temporal-convergence
certification. The development baseline's spatial-grid check supported retaining
the shared 1,024-by-199 solution grid and 1,024-by-200 residual midpoint grid.
The [separate ten-seed campaign](../output/burgers/burgers_nu_0p001_10seed/README.md)
completed all 50 runs at the frozen settings on new seeds; its outcomes follow.

## Frozen evaluation at nu 0.001

The [five-method campaign](../output/burgers/burgers_nu_0p001_10seed/README.md)
completed all 50 planned runs on paired seeds 4000–4009, using the N4096 working
reference and frozen **sigma = 1e-6**. All runs record source revision
`5a1844b`, the same pinned dependency versions, CUDA execution, and the accepted
reference fingerprint. All saved outcomes are finite, with no reported
execution failures. Restoring all final checkpoints reproduced saved predictions
exactly and the five saved error metrics within `1e-12 + 1e-10 * abs(saved)`.
Initial point designs match across methods for each seed, constraints stay
fixed, and physics points remain fixed during L-BFGS.

Primary summaries retain all ten seeds and use mean ± sample SD. Solution L2
is percent; residual RMS is unnormalized. Supplementary 10% trimmed means remove
one minimum and one maximum independently for each error metric.

| Method | Completed seeds | Solution L2 (%) | Trimmed solution L2 (%) | Residual RMS | Trimmed residual RMS | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Hammersley | 10/10 | 51.03469 ± 16.17762 | 49.59366 | 3.778311 ± 1.206309 | 3.690066 | 8800.7 ± 7.2 |
| Random resampling | 10/10 | 42.21336 ± 22.60381 | 40.59296 | 2.881772 ± 2.353171 | 2.425556 | 8767.8 ± 18.5 |
| RAD | 10/10 | 56.13778 ± 21.71956 | 56.79151 | 3.384161 ± 2.249354 | 3.193564 | 9050.1 ± 12.0 |
| PACMANN | 10/10 | 49.13478 ± 22.87606 | 49.30347 | 3.520678 ± 1.770670 | 3.234714 | 9069.3 ± 12.6 |
| PACMANN + diffusion, sigma 1e-6 | 10/10 | 60.68995 ± 22.40796 | 62.92386 | 4.861444 ± 2.652718 | 4.493992 | 9060.9 ± 10.8 |

Paired differences are first method minus second over the same ten seeds;
negative values favor the first method. Solution differences are percentage
points; residual differences retain RMS units. Counts are improved / tied /
worse. All ten pairs are retained.

| Contrast | Solution difference (pp), mean ± sample SD | Improved / tied / worse | Residual difference, mean ± sample SD | Improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| PACMANN + diffusion − PACMANN | +11.555165 ± 34.604971 | 4 / 0 / 6 | +1.340766 ± 3.454162 | 2 / 0 / 8 |
| RAD − Fixed Hammersley | +5.103084 ± 24.884789 | 3 / 0 / 7 | -0.394151 ± 2.738495 | 6 / 0 / 4 |
| PACMANN − Fixed Hammersley | -1.899914 ± 26.011056 | 5 / 0 / 5 | -0.257634 ± 1.770047 | 6 / 0 / 4 |
| PACMANN + diffusion − Fixed Hammersley | +9.655251 ± 33.975815 | 3 / 0 / 7 | +1.083132 ± 3.383954 | 2 / 0 / 8 |
| RAD − Random resampling | +13.924422 ± 26.254978 | 3 / 0 / 7 | +0.502389 ± 2.801648 | 5 / 0 / 5 |
| PACMANN − Random resampling | +6.921424 ± 29.624584 | 4 / 0 / 6 | +0.638906 ± 2.665429 | 3 / 0 / 7 |
| PACMANN + diffusion − Random resampling | +18.476589 ± 34.931055 | 3 / 0 / 7 | +1.979672 ± 3.857726 | 3 / 0 / 7 |

Random resampling has the lowest mean and trimmed-mean error for both outcomes.
PACMANN has slightly lower mean solution and residual errors than fixed
Hammersley, but solution improvements occur in only five of ten pairs and the
paired variability is large. All solution relative L2 errors range from
10.48282% to 93.02576%, indicating poor solution accuracy across methods under
the unchanged training budget. No tested adaptive method improves on random
resampling's mean or trimmed-mean global errors in this batch.

At the development-selected sigma, diffusion raises PACMANN's mean solution
error from 49.13478% to 60.68995% and residual RMS from 3.520678 to 4.861444.
It lowers solution error in four of ten seeds and residual error in two.
These held-out outcomes do not support a diffusion improvement at this setting.
All runs completed 35,000 Adam steps. L-BFGS iterations total 15,000 per run
except random-resampling seed 4004, which completed 15,986. Full per-seed scores,
constraint errors, and actual optimizer work are in the campaign README and
artifacts. Timing uses ten concurrent seeds per method on one RTX 5070 (12 GB),
float64, and one numerical CPU thread per worker; method batches run sequentially.

The N2048–N4096 solution disagreement supports the working reference without
bounding absolute error or certifying temporal convergence. The baseline
spatial-grid check covers one model; feature-region errors have not been
assessed. Results concern this viscosity, fixed training budget, and per-viscosity
tuning policy. They do not isolate sharpness as a cause of method differences.
Existing cross-regime figures retain their declared inputs; this campaign is
reported separately here.

## Bounded alpha refinement

The accepted development checkpoint `137a091` on `hyperparameter-tuning`
retains all 72 new screening runs and 24 finalist extensions, plus the 36
matching earlier outcomes. Each of six finite candidates per viscosity was
scored on seeds 3000–3005; the two lowest means were extended with 3006–3009.
Select by arithmetic mean final solution relative L2 across all ten finalist
seeds, with exact ties favoring larger alpha. Residuals and variability do not
select alpha. Controller mathematics, base sigma, training budgets, references,
and scoring grids remained frozen. Full screening tables, per-seed summaries,
and artifacts remain on the tuning branch; the initial three-seed conclusions
are retained there separately.

Solution L2 below is percent; residual RMS is unnormalized. All ten development
outcomes are retained in each row, including large errors.

| ν | α | Solution L2 (%), mean ± sample SD | Median L2 (%) | Residual RMS, mean ± sample SD | Selected |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.01/π | 0.5 | 0.077799 ± 0.0362828 | 0.0724477 | 0.00430629 ± 0.00118082 | Yes |
| 0.01/π | 10 | 0.0925367 ± 0.0593394 | 0.0807971 | 0.0044491 ± 0.00151478 | — |
| 0.01 | 20 | 0.0227387 ± 0.00584572 | 0.0230059 | 0.0013328 ± 0.000294518 | Yes |
| 0.01 | 100 | 0.0229158 ± 0.00814031 | 0.0213488 | 0.00133439 ± 0.000225659 | — |
| 0.001 | 10 | 55.3996 ± 16.5374 | 52.9626 | 4.71422 ± 2.70077 | — |
| 0.001 | 20 | 41.4803 ± 26.1256 | 35.1461 | 3.75603 ± 2.04166 | Yes |

Freeze alpha 0.5 with sigma₀ = 1e-4 at ν = 0.01/π, and alpha 20 with sigma₀ =
1e-3 at ν = 0.01 and 1e-6 at ν = 0.001. Alpha 20 narrowly overtook alpha 100
at ν = 0.01; the decision follows the prescribed mean criterion without
establishing clear separation. At ν = 0.001, the selected errors range from
5.17880% to 91.2664%, so successful execution still does not imply reliable
solution recovery under the fixed budget.

The refinement used two RTX 5090 GPUs, with one viscosity sweep on one and
two sharing the other. Alpha batches were sequential within each sweep;
screening used three or six concurrent seeds per batch and finalist extensions
used four. Keep timings separate from the historical RTX 5070 evaluations.

The [frozen follow-up protocol](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/README.md)
completed all 30 evaluation runs on seeds 4000–4009. The earlier
alpha 1 evaluation at ν = 0.01/π remains retained. These development results
do not establish evaluation improvement or a local-attenuation advantage.
Previously inspected evaluation outcomes motivated refinement, limiting
confirmation claims. The constant endpoint at ν = 0.1 is retained, and π/100
is excluded from this extension. No further search expansion or controller
change is part of the accepted round.


## Refined adaptive diffusion evaluation

All **30 frozen-setting runs** completed on paired seeds 4000–4009, after
alpha selection in tuning checkpoint `137a091`. New runs record source
`a77af26`, the accepted per-viscosity references, and the pinned dependency
versions. The [shared campaign protocol](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/README.md)
links all three configurations and per-seed results. Restoring all final
checkpoints reproduced saved predictions and all five scientific metrics;
initial designs match the original controls, constraints stay fixed, and
physics points do not move during L-BFGS. No execution failures were reported.
All large-error outcomes remain in the summaries.

Primary summaries use all ten seeds. Solution L2 is percent and residual RMS
is unnormalized. Supplementary trimmed means remove one minimum and one maximum
independently for each metric; they do not replace the primary means or remove
pairs. The method was selected using solution error, without residual retuning.

| ν | α | Solution L2 (%), mean ± sample SD | Median L2 (%) | Trimmed L2 (%) | Residual RMS, mean ± sample SD | Trimmed residual RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01/π | 0.5 | 0.09039798 ± 0.06054586 | 0.06735393 | 0.07886158 | 0.004860189 ± 0.001355511 | 0.004708594 |
| 0.01 | 20 | 0.02713751 ± 0.01106522 | 0.02410667 | 0.02628926 | 0.001595 ± 0.0005213539 | 0.001515103 |
| 0.001 | 20 | 60.65736 ± 21.10718 | 61.53358 | 62.36877 | 5.90893 ± 3.111864 | 5.741829 |

### Paired comparisons with the existing methods

Differences are adaptive diffusion minus the named comparator, over the same ten
seeds. Negative values favor adaptive diffusion. Solution differences are
percentage points; residual differences retain RMS units. Counts are improved /
tied / worse. All comparisons retain every seed.

| ν | Comparator | Solution difference, mean ± sample SD | Improved / tied / worse | Residual difference, mean ± sample SD | Improved / tied / worse |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.01/π | Fixed Hammersley | -6.70473 ± 20.1032 | 10 / 0 / 0 | -0.439601 ± 1.30799 | 10 / 0 / 0 |
| 0.01/π | Random resampling | -0.35754 ± 0.333966 | 9 / 0 / 1 | -0.0152229 ± 0.00944659 | 10 / 0 / 0 |
| 0.01/π | RAD | -0.334627 ± 1.11186 | 6 / 0 / 4 | -0.0100319 ± 0.0260637 | 5 / 0 / 5 |
| 0.01/π | PACMANN | -11.8229 ± 25.0688 | 5 / 0 / 5 | -0.58907 ± 1.24222 | 6 / 0 / 4 |
| 0.01/π | Constant diffusion | -12.6388 ± 23.5336 | 5 / 0 / 5 | -0.77453 ± 1.55783 | 7 / 0 / 3 |
| 0.01 | Fixed Hammersley | +0.0155808 ± 0.0120318 | 1 / 0 / 9 | +0.000678492 ± 0.000557649 | 0 / 0 / 10 |
| 0.01 | Random resampling | +0.00764 ± 0.0129465 | 3 / 0 / 7 | +0.000388864 ± 0.000526824 | 2 / 0 / 8 |
| 0.01 | RAD | +0.00990091 ± 0.0125206 | 3 / 0 / 7 | +0.00070478 ± 0.000457619 | 0 / 0 / 10 |
| 0.01 | PACMANN | -0.00530288 ± 0.0186071 | 7 / 0 / 3 | -0.000206194 ± 0.000555323 | 8 / 0 / 2 |
| 0.01 | Constant diffusion | +0.00140947 ± 0.00849228 | 5 / 0 / 5 | +2.40483e-05 ± 0.000331067 | 5 / 0 / 5 |
| 0.001 | Fixed Hammersley | +9.62267 ± 33.7028 | 3 / 0 / 7 | +2.13062 ± 3.43666 | 2 / 0 / 8 |
| 0.001 | Random resampling | +18.444 ± 25.0737 | 3 / 0 / 7 | +3.02716 ± 2.2849 | 1 / 0 / 9 |
| 0.001 | RAD | +4.51958 ± 21.6678 | 4 / 0 / 6 | +2.52477 ± 3.42353 | 2 / 0 / 8 |
| 0.001 | PACMANN | +11.5226 ± 32.1575 | 3 / 0 / 7 | +2.38825 ± 2.54531 | 3 / 0 / 7 |
| 0.001 | Constant diffusion | -0.0325832 ± 25.2297 | 6 / 0 / 4 | +1.04749 ± 4.20303 | 3 / 0 / 7 |

At **ν = 0.01/π**, adaptive diffusion has the lowest observed mean solution
and residual errors among the six methods. All ten solution errors lie between
**0.04106% and 0.23203%**; no outcome approaches the earlier large-error runs.
Both metrics improve in all ten pairs against fixed Hammersley. Against random
resampling, solution error improves in nine pairs and residual RMS in all ten.
The advantage over ordinary PACMANN and constant diffusion is mainly in the
large-error tail: solution error improves in only five of ten pairs against
each, while mean error drops substantially. PACMANN retains a lower median
solution error (0.05659% versus 0.06735%); the median same-seed solution ratio
against constant diffusion is 1.018, despite adaptive diffusion's lower mean.
The outcome supports lower errors in this batch, not an established bound on
instability or tail risk.

The initial alpha 1 batch at this viscosity remains in
`burgers_nu_0p0031830989_10seed/pacmann_adaptive_diffusion/`. Changing to the
separately selected alpha 0.5 lowers mean solution error from **19.2108% to
0.09040%**, median from 0.15876% to 0.06735%, and mean residual RMS from
1.30777 to 0.004860. Both errors improve in seven of ten paired seeds. The
initial data have not been overwritten or relabelled as the new setting.

At **ν = 0.01**, adaptive diffusion lowers both mean errors relative to ordinary
PACMANN, with lower solution error in seven pairs and residual RMS in eight.
Constant diffusion nevertheless has slightly lower means for both metrics;
each metric improves in five of ten adaptive-versus-constant pairs. Fixed
Hammersley has lower solution error in nine pairs and lower residual RMS in all
ten. Local attenuation does not provide an additional overall benefit over
constant diffusion in this smoother case.

At **ν = 0.001**, solution errors remain large, from 21.7999% to 85.8235%.
Mean solution error is almost unchanged from constant diffusion (60.6574%
versus 60.6899%), but mean residual RMS rises from 4.86144 to 5.90893. Random
resampling retains lower mean solution and residual errors. This result does
not support adaptive diffusion as a remedy for the sharper regime under the
current budget.

The favorable result is conditional on the tested ν = 0.01/π setting. Adaptive
diffusion was tuned per viscosity after earlier evaluation outcomes had been
inspected; these paired seeds do not provide untouched confirmation. Ten seeds
do not establish stability or general superiority, and the attenuation rule
also changes total injected noise. These comparisons do not isolate spatial
localization as the cause of the improvement. Reference limitations and the
unmeasured feature-region errors remain as stated in the study context.

Execution used float64 and the pinned stack on two RTX 5090 GPUs: ten concurrent
seeds for ν = 0.01/π on one GPU, and two overlapping ten-seed viscosity batches
sharing the other, up to 20 workers. Each worker used one numerical CPU thread.
Different completion times changed contention. Retain the measured training
seconds in campaign tables, but do not compare them directly with the original
RTX 5070 timings or interpret them as isolated sampler cost. The matched
RTX 5070 timing check remains pending. The four shared figures and their
four-viscosity presentation copies now use the refined settings; the initial
alpha 1 attenuation diagnostic remains explicitly associated with its original
campaign. This completes the accepted extension without a further search or
controller modification.
