# Results for peer review 2

The first submission proposed adding constant Gaussian point diffusion to
original PACMANN, which has no Gaussian point noise, and compared that extension
with the existing methods. The second submission evaluates gradient-dependent
attenuation of the noise we added.

This compact submission retains **290 final evaluation records**: the original
250, ten initial adaptive-diffusion outcomes, and 30 refined adaptive outcomes.
The [review guide](peer_review.md#study-design) explains pairing, tuning,
reference checks, and limitations. Every planned evaluation seed remains,
including unfavorable results.

The current figures summarize **280 distinct trained models**, using the refined
adaptive setting at nu = 0.01/pi. The initial alpha-1 batch is reported separately.
The adaptive endpoint at nu = 0.1 reuses constant-diffusion outcomes; pi/100 has
no adaptive batch. Reused values are not independent replications.
Figures and numerical records come from
[research checkpoint 6a6a4fbb](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb),
which retains the complete artifacts and reproducible analysis code.

## Final-model accuracy

![All planned final outcomes](figures/burgers_regime_comparison/final_errors.png)

Full-seed arithmetic means are primary. SD is the sample standard deviation;
medians describe typical outcomes. Supplementary trimmed means in campaign
tables do not replace means or remove seeds from paired comparisons. These
are descriptive results, without a claim of statistical significance.

| Viscosity | Method | Solution L2 (%), mean ± SD | Median L2 (%) | Residual RMS, mean ± SD | Median RMS |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1 | Hammersley | 0.0141698 ± 0.00366689 | 0.0138092 | 0.00064472 ± 0.000161939 | 0.000579153 |
| 0.1 | Random | 0.0124963 ± 0.00356913 | 0.0135226 | 0.000655814 ± 0.000100989 | 0.000628416 |
| 0.1 | RAD | 0.0135256 ± 0.00315635 | 0.0128683 | 0.000541087 ± 6.55004e-05 | 0.000542434 |
| 0.1 | PACMANN | 0.0158011 ± 0.002641 | 0.0155712 | 0.000906068 ± 0.000145751 | 0.000890724 |
| 0.1 | PACMANN + constant diffusion | 0.0146387 ± 0.00433705 | 0.0129464 | 0.000806642 ± 0.000118782 | 0.000776528 |
| 0.1 | Adaptive endpoint (reused) | 0.0146387 ± 0.00433705 | 0.0129464 | 0.000806642 ± 0.000118782 | 0.000776528 |
| pi/100 | Hammersley | 0.00962674 ± 0.00273221 | 0.00929517 | 0.000676303 ± 9.32936e-05 | 0.000677793 |
| pi/100 | Random | 0.0115675 ± 0.00341113 | 0.0111589 | 0.000767601 ± 0.000143477 | 0.000708492 |
| pi/100 | RAD | 0.0115145 ± 0.00186473 | 0.0119496 | 0.000682291 ± 0.00011792 | 0.000703676 |
| pi/100 | PACMANN | 0.0167485 ± 0.00471155 | 0.0156516 | 0.00111432 ± 0.000202999 | 0.00111707 |
| pi/100 | PACMANN + constant diffusion | 0.0158724 ± 0.00444685 | 0.0155103 | 0.00113237 ± 0.000241172 | 0.00109351 |
| 0.01 | Hammersley | 0.0115567 ± 0.00282369 | 0.0111231 | 0.000916508 ± 0.00012836 | 0.000904079 |
| 0.01 | Random | 0.0194975 ± 0.00456948 | 0.0181592 | 0.00120614 ± 0.000175615 | 0.00122273 |
| 0.01 | RAD | 0.0172366 ± 0.00431413 | 0.0163851 | 0.00089022 ± 9.39736e-05 | 0.000868863 |
| 0.01 | PACMANN | 0.0324404 ± 0.0130586 | 0.0297024 | 0.00180119 ± 0.000268183 | 0.00172935 |
| 0.01 | PACMANN + constant diffusion | 0.025728 ± 0.007857 | 0.024191 | 0.00157095 ± 0.000398408 | 0.00151279 |
| 0.01 | PACMANN + adaptive diffusion | 0.0271375 ± 0.0110652 | 0.0241067 | 0.001595 ± 0.000521354 | 0.00142149 |
| 0.01/pi | Hammersley | 6.79513 ± 20.0874 | 0.445325 | 0.444461 ± 1.30908 | 0.0315235 |
| 0.01/pi | Random | 0.447938 ± 0.332742 | 0.3848 | 0.0200831 ± 0.00952523 | 0.0173181 |
| 0.01/pi | RAD | 0.425025 ± 1.09462 | 0.0664173 | 0.0148921 ± 0.027241 | 0.00504327 |
| 0.01/pi | PACMANN | 11.9133 ± 25.0531 | 0.0565891 | 0.593931 ± 1.24336 | 0.00486016 |
| 0.01/pi | PACMANN + constant diffusion | 12.7292 ± 23.518 | 0.116317 | 0.77939 ± 1.55871 | 0.00486762 |
| 0.01/pi | PACMANN + adaptive diffusion | 0.090398 ± 0.0605459 | 0.0673539 | 0.00486019 ± 0.00135551 | 0.00460031 |
| 0.001 | Hammersley | 51.0347 ± 16.1776 | 46.1556 | 3.77831 ± 1.20631 | 3.59424 |
| 0.001 | Random | 42.2134 ± 22.6038 | 36.0089 | 2.88177 ± 2.35317 | 2.12479 |
| 0.001 | RAD | 56.1378 ± 21.7196 | 52.0033 | 3.38416 ± 2.24935 | 3.13541 |
| 0.001 | PACMANN | 49.1348 ± 22.8761 | 48.2719 | 3.52068 ± 1.77067 | 3.06421 |
| 0.001 | PACMANN + constant diffusion | 60.6899 ± 22.408 | 61.5355 | 4.86144 ± 2.65272 | 4.18669 |
| 0.001 | PACMANN + adaptive diffusion | 60.6574 ± 21.1072 | 61.5336 | 5.90893 ± 3.11186 | 5.66192 |

Solution L2 is percent; residual RMS is unnormalized. The repeated adaptive
endpoint row at nu = 0.1 is the same ten constant-diffusion records.

At **nu = 0.01/pi**, refined adaptive diffusion has the lowest observed means,
with solution errors ranging from 0.04106% to 0.23203%. It does not improve the
median over ordinary PACMANN: 0.06735% versus 0.05659%. Its favorable mean mainly
reflects the absence of the earlier very large-error outcomes in this batch;
ten seeds do not establish a reduction in rare-event risk.

At **nu = 0.01**, adaptive diffusion improves means over ordinary PACMANN but
constant diffusion has slightly lower means on both metrics. At **nu = 0.001**,
all methods have large errors. Adaptive solution error is almost unchanged from
constant diffusion, while mean residual RMS rises from 4.86144 to 5.90893.
There is no consistent cross-regime advantage.

## Paired comparisons

![Ratios relative to Hammersley and random sampling](figures/burgers_regime_comparison/baseline_ratios.png)

![Constant and adaptive diffusion effects](figures/burgers_regime_comparison/diffusion_ratios.png)

Each ratio compares the same seed and viscosity. Below one favors the numerator
method over the named baseline. In the diffusion plot, the right panels include
ordinary PACMANN and adaptive diffusion relative to constant diffusion. Black
bars mark medians of the paired ratios. Viscosities are not pooled as independent
replications.

Differences below are adaptive minus comparator. Solution differences are
percentage points; residual differences retain RMS units. Counts are improved /
tied / worse. Every contrast contains all ten pairs.

| Viscosity | Comparator | Mean solution difference ± SD | Improved / tied / worse | Mean residual difference ± SD | Improved / tied / worse |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.01 | PACMANN | -0.00530288 ± 0.0186071 | 7 / 0 / 3 | -0.000206194 ± 0.000555323 | 8 / 0 / 2 |
| 0.01 | PACMANN + constant diffusion | 0.00140947 ± 0.00849228 | 5 / 0 / 5 | 2.40483e-05 ± 0.000331067 | 5 / 0 / 5 |
| 0.01/pi | PACMANN | -11.8229 ± 25.0688 | 5 / 0 / 5 | -0.58907 ± 1.24222 | 6 / 0 / 4 |
| 0.01/pi | PACMANN + constant diffusion | -12.6388 ± 23.5336 | 5 / 0 / 5 | -0.77453 ± 1.55783 | 7 / 0 / 3 |
| 0.001 | PACMANN | 11.5226 ± 32.1575 | 3 / 0 / 7 | 2.38825 ± 2.54531 | 3 / 0 / 7 |
| 0.001 | PACMANN + constant diffusion | -0.0325832 ± 25.2297 | 6 / 0 / 4 | 1.04749 ± 4.20303 | 3 / 0 / 7 |

At nu = 0.01/pi, adaptive diffusion improves solution error in only five of ten
pairs against either PACMANN or constant diffusion. Its median solution ratio
to constant diffusion is 1.018 despite the much lower arithmetic mean error.
Against Hammersley, both errors improve in all ten pairs; against random
resampling, solution error improves in nine and residual error in all ten.
These conditional comparisons do not establish general superiority.

## Initial adaptive evaluation

The [initial alpha-1 campaign](../output/burgers/burgers_nu_0p0031830989_10seed/README.md)
at nu = 0.01/pi is retained separately. Its mean solution L2 was **19.2108%**
and residual RMS **1.30777**, compared with **12.7292%** and **0.77939** for
constant diffusion. Its median solution error was 0.15876%, also higher than
constant diffusion's 0.11632%. Five of ten solution pairs improved, but the
means did not support an overall benefit.

After refinement on separate development seeds, alpha 0.5 gave mean solution
L2 **0.09040%** and residual RMS **0.004860**. The initial outcomes were neither
overwritten nor relabelled. This comparison is developmental evidence, since
refinement followed inspection of earlier evaluation outcomes.

## Final-model error over physical time

![Error profiles of final models over physical time](figures/burgers_regime_comparison/solution_error_over_time.png)

These curves evaluate the final models over the PDE time coordinate, rather
than showing optimizer progress. Means and medians use all ten seeds at each
time. Dotted lines mark the time of maximum sampled reference gradient, not a
precise front-onset time.

The original nu = 0.01/pi median profiles motivated local control: ordinary
PACMANN becomes more favorable after front development, whereas diffusion may
help earlier. Those are separately trained models. The temporal observation
does not establish that combining their favorable behavior locally will improve
global accuracy. Refined adaptive diffusion does not consistently lower the
final-model median profile; the sharper nu = 0.001 case remains inaccurate.

## Selection and interpretation limits

The [guide](peer_review.md#adaptive-diffusion-development) describes six-seed
screening and ten-seed finalist selection. Frozen settings are sigma0 = 1e-4,
alpha = 0.5 at nu = 0.01/pi, and alpha = 20 with sigma0 = 1e-3 at nu = 0.01 and
1e-6 at nu = 0.001. At nu = 0.1, the accepted choice remains constant diffusion.
Development records are retained at
[tuning checkpoint 137a091](https://github.com/hierr/pinn-collocation-dynamics/tree/137a091).

Selection used mean solution L2; residuals were evaluated with that same setting.
The already inspected evaluation seeds make this an exploratory follow-up rather
than untouched confirmation. One PDE family, asymmetric per-viscosity tuning,
variable reference checks, and coupled changes in solution properties limit
generalization. Attenuation also reduces total noise, so the comparisons do not
isolate spatial localization as the cause of a benefit. Further joint tuning or
controller changes are untested possibilities.

The original campaigns used an RTX 5070, while refined adaptive campaigns used
RTX 5090 GPUs with different concurrency and contention. Retain recorded training
seconds for provenance, but do not interpret their differences as isolated
sampler overhead. A matched RTX 5070 timing check remains pending.

## Retained evidence and reproduction

All 290 runs retain their original `config.yaml`, `metadata.json`, `status.json`,
and `metrics.json`. The [ordinary PACMANN example](../output/burgers/burgers_nu_0p0031830989_10seed/pacmann_adam/seed_4000/)
and [refined adaptive example](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/pacmann_adaptive_diffusion/seed_4000/)
also retain complete artifacts. See the [dictionary](output_format.md) and
[inspection route](peer_review.md#inspecting-the-saved-examples).

The optional [review demo](../scripts/run_peer_review.py) exercises the pipeline
with reduced budgets. It does not reproduce the scientific table. The full
[figure-generation script](https://github.com/hierr/pinn-collocation-dynamics/blob/6a6a4fbb/scripts/analysis/burgers_regime_comparison.py)
uses complete saved predictions at the fixed research checkpoint; those large
artifacts remain there, as in the first compact submission.
