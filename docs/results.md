# Results for peer review 2

We study whether adapting collocation points helps PINNs resolve steep solution
gradients, and whether adding diffusion improves PACMANN. The first comparison
evaluated fixed Hammersley, random resampling, RAD, original PACMANN, and our
constant-diffusion modification at five Burgers viscosities: 0.1, pi/100, 0.01,
0.01/pi, and 0.001. Original PACMANN has no Gaussian point noise; that noise is
our addition.

We then evaluated **adaptive diffusion**, which reduces the added noise where
the network predicts steep spatial gradients. Each method uses ten evaluation
seeds, 4000–4009, with matched initial network weights and training points within
each viscosity. Network architecture, point budgets, and training schedules are
also matched. Every planned outcome is included, including very inaccurate runs.

The main comparisons below use the adaptive settings selected after an expanded
hyperparameter search. An earlier ten-seed adaptive test did not improve on
constant diffusion; its results and the resulting revision of parameter selection
are explained [separately](#initial-adaptive-evaluation). The
[review guide](peer_review.md#study-design) describes the complete study design.

## Compared settings and evaluation

The base amplitude `sigma0` sets the amount of Gaussian point noise. The
adaptive parameter `alpha` controls its attenuation by the predicted spatial
gradient, normalized by the initial condition's maximum gradient. Smaller alpha
suppresses noise more strongly at a given predicted gradient.

Base amplitudes were selected separately for each viscosity and then held fixed
while selecting alpha. Selection used mean final solution L2 on separate tuning
seeds. Residual error was evaluated using the same selected settings, without
retuning for that metric.

| Viscosity | Base sigma0 | Adaptive alpha used in the current comparison |
| --- | ---: | ---: |
| 0.01 | 1e-3 | 20 |
| 0.01/pi | 1e-4 | 0.5 |
| 0.001 | 1e-6 | 20 |

At nu = 0.1, the earlier parameter search favored constant diffusion, which is
the adaptive rule's limit without attenuation. Its existing ten results are
therefore shown again under the adaptive label; they are the same models, not
additional replications. At pi/100, only the original five methods were evaluated.

All scores use the final model after the complete Adam/L-BFGS schedule:

- **Solution error:** relative L2 against a numerical reference on a common grid
  of 1,024 uniform spatial points and 199 reference times, reported in percent.
  Reference values are interpolated in space onto that grid and are used only
  for evaluation.
- **PDE error:** unnormalized residual RMS on a fixed 1,024-by-200 midpoint grid,
  shared across methods and separate from their training collocation points.

The tables report arithmetic means, sample standard deviations (SD), and medians
over all ten evaluation seeds. Means are the primary summaries; medians help
interpret cases where a few very large errors dominate the mean. Supplementary
trimmed means in campaign tables do not replace these summaries or remove seeds
from paired comparisons. The results are descriptive, without a claim of
statistical significance.

## Final-model accuracy

Each dot in the figure represents one evaluation seed; black diamonds show
means and horizontal black bars show medians. G denotes the largest sampled
absolute spatial gradient in the reference solution. It characterizes the
solution regime, rather than a gradient estimated by one of the trained models.

![All planned final outcomes](figures/burgers_regime_comparison/final_errors.png)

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
row at nu = 0.1 contains the same ten constant-diffusion results.

At **nu = 0.01/pi**, adaptive diffusion has the lowest observed means, with
solution errors ranging from 0.04106% to 0.23203%. PACMANN and constant diffusion
produced several very inaccurate runs, whereas this adaptive-diffusion batch
did not. This gives adaptive diffusion a much lower observed mean error.
However, its median is higher than PACMANN's: 0.06735% versus 0.05659%, and it
improves solution error in only five of ten matched pairs against either
PACMANN or constant diffusion. The favorable mean therefore does not demonstrate
consistently better accuracy or a lower probability of very inaccurate runs in
future evaluations.

At **nu = 0.01**, adaptive diffusion improves means over ordinary PACMANN but
constant diffusion has slightly lower means on both metrics. At **nu = 0.001**,
all methods have large errors. Adaptive solution error is almost unchanged from
constant diffusion, while mean residual RMS rises from 4.86144 to 5.90893.
There is no consistent cross-regime advantage.

## Paired comparisons

These comparisons examine whether an advantage occurs consistently across
matched repetitions, rather than only in the aggregate mean. Each pair uses
the same seed and viscosity, and therefore matching starting conditions.

![Ratios relative to Hammersley and random sampling](figures/burgers_regime_comparison/baseline_ratios.png)

In this figure, each method's error is divided by the Hammersley or random
resampling error for the same seed. A ratio below one means that the method
has lower error than the named baseline. Black bars show the median paired
ratio. Comparisons are made separately at each viscosity.

![Constant and adaptive diffusion effects](figures/burgers_regime_comparison/diffusion_ratios.png)

The diffusion figure uses the same paired-ratio calculation. Its left panels
compare diffusion variants with ordinary PACMANN; its right panels compare
ordinary PACMANN and adaptive diffusion with constant diffusion.

The table below reports adaptive error minus comparator error, so negative
differences favor adaptive diffusion. Solution differences are percentage
points; residual differences retain RMS units. The improved / tied / worse
counts show how many individual pairs favor adaptive diffusion, tie, or favor
the comparator. Each row uses all ten pairs.

| Viscosity | Comparator | Mean solution difference ± SD | Improved / tied / worse | Mean residual difference ± SD | Improved / tied / worse |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.01 | PACMANN | -0.00530288 ± 0.0186071 | 7 / 0 / 3 | -0.000206194 ± 0.000555323 | 8 / 0 / 2 |
| 0.01 | PACMANN + constant diffusion | 0.00140947 ± 0.00849228 | 5 / 0 / 5 | 2.40483e-05 ± 0.000331067 | 5 / 0 / 5 |
| 0.01/pi | PACMANN | -11.8229 ± 25.0688 | 5 / 0 / 5 | -0.58907 ± 1.24222 | 6 / 0 / 4 |
| 0.01/pi | PACMANN + constant diffusion | -12.6388 ± 23.5336 | 5 / 0 / 5 | -0.77453 ± 1.55783 | 7 / 0 / 3 |
| 0.001 | PACMANN | 11.5226 ± 32.1575 | 3 / 0 / 7 | 2.38825 ± 2.54531 | 3 / 0 / 7 |
| 0.001 | PACMANN + constant diffusion | -0.0325832 ± 25.2297 | 6 / 0 / 4 | 1.04749 ± 4.20303 | 3 / 0 / 7 |

At nu = 0.01/pi, the five improved and five worse solution-error pairs against
constant diffusion explain why the much lower mean does not imply a consistent
advantage. The median paired solution-error ratio is 1.018, slightly above one.
Against Hammersley, both errors improve in all ten pairs; against random
resampling, solution error improves in nine and residual error in all ten.
The observed advantage therefore depends on the comparator and metric; it does
not establish general superiority.

## Initial adaptive evaluation

The first alpha search used three tuning seeds and selected alpha = 1 at
nu = 0.01/pi. We then evaluated that setting on ten evaluation seeds. This
[initial adaptive test](../output/burgers/burgers_nu_0p0031830989_10seed/README.md)
gave mean solution L2 **19.2108%** and mean residual RMS **1.30777**, compared
with **12.7292%** and **0.77939** for constant diffusion. Its median solution
error was also higher: 0.15876% versus 0.11632%. Five of ten solution pairs
improved, but the means did not support an overall benefit.

We therefore expanded parameter selection to six tuning seeds per candidate,
then ten for the two leading candidates, while keeping the controller formula
and base noise amplitude fixed. This selected alpha = 0.5. Evaluation with the
same ten evaluation seeds gave mean solution L2 **0.09040%** and mean residual
RMS **0.004860**. The initial alpha-1 results remain reported separately from
the current figures. Because refinement followed inspection of the earlier
evaluation outcomes, this is an exploratory follow-up, not independent
confirmation of the revised method.

## Final-model error over physical time

![Error profiles of final models over physical time](figures/burgers_regime_comparison/solution_error_over_time.png)

At each physical time, we compute each final model's spatial relative L2 error,
then take the mean or median across the ten seeds. These profiles show where
in the PDE's time evolution the final models are accurate; they do not track
optimizer iterations. Dotted lines mark the time of maximum sampled reference
gradient, rather than a precise front-onset time.

At nu = 0.01/pi, the median profiles of the earlier methods motivated adaptive
diffusion: ordinary PACMANN becomes more favorable than constant diffusion
after front development, whereas constant diffusion may help earlier. The
proposed controller aimed to retain noise in smoother regions and suppress it
near steep fronts. However, these curves come from separately trained models;
their favorable portions cannot simply be combined. The adaptive model must
be trained with the controller throughout the sampling updates.

The resulting adaptive diffusion does not consistently lower the median error
profile. At the sharper nu = 0.001 case, the final models remain inaccurate.

## Selection and interpretation limits

The [guide](peer_review.md#adaptive-diffusion-alpha-selection)
describes the six-seed candidate comparison and extension of the two leading
candidates to ten tuning seeds. Complete tuning records are retained at
[tuning checkpoint 137a091](https://github.com/hierr/pinn-collocation-dynamics/tree/137a091).

Although hyperparameters were selected with separate tuning seeds, we revised
that selection after examining earlier evaluation results and then evaluated
again with the same evaluation seeds. These results are therefore an
exploratory follow-up rather than an independent confirmation.

Our noise parameters were tuned separately for each viscosity, while the other
sampling methods retained upstream settings. The comparison therefore includes
unequal tuning effort. It concerns one PDE family, and changing viscosity also
changes solution amplitude and temporal evolution; differences cannot be
attributed to maximum gradient alone.

Reference checks also differ across viscosities. The generated solution was
compared with the available upstream reference at nu = 0.01/pi and between
spatial resolutions at nu = 0.001. The other viscosities lack an independent
accuracy comparison. These checks do not establish absolute reference accuracy
in every regime.

Finally, attenuation reduces the total amount of noise as well as changing
where it is applied. The comparisons do not isolate spatial localization as
the cause of a benefit. Joint tuning of sigma0 and alpha, or changes to the
controller, remain untested possibilities.

The five-method campaigns used an RTX 5070, while the adaptive campaigns used
RTX 5090 GPUs with different numbers of simultaneous runs and different sharing
conditions. Their recorded training times therefore cannot establish the
relative computational cost of the samplers. A matched RTX 5070 timing
comparison has not been performed.

## Retained evidence and reproduction

This branch retains final records for 290 trained models: 250 from the
five-method study, 30 from the expanded adaptive evaluation, and ten from the
initial adaptive test. The current figures use the first two groups, totaling
280 distinct models. Reusing constant-diffusion outcomes at nu = 0.1 adds no
new models.

Every model retains its original `config.yaml`, `metadata.json`, `status.json`,
and `metrics.json`. The [ordinary PACMANN example](../output/burgers/burgers_nu_0p0031830989_10seed/pacmann_adam/seed_4000/)
and [refined adaptive example](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/pacmann_adaptive_diffusion/seed_4000/)
also retain complete artifacts. See the [dictionary](output_format.md) and
[inspection route](peer_review.md#inspecting-the-saved-examples).

The optional [review demo](../scripts/run_peer_review.py) exercises the pipeline
with reduced budgets. It does not reproduce the scientific table. The full
[figure-generation script](https://github.com/hierr/pinn-collocation-dynamics/blob/6a6a4fbb/scripts/analysis/burgers_regime_comparison.py)
uses complete saved predictions at
[research checkpoint 6a6a4fbb](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb),
which retains full artifacts, figures, and their reproducible analysis code.
