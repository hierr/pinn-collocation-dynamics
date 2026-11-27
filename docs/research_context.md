# Research context

This independent study investigates collocation dynamics in physics-informed
neural networks, with a possible publication as its longer-term objective.
This document records the scientific purpose, study plan, and decisions that
connect the study phases. Campaign-specific reasoning and execution instructions
belong in campaign READMEs, comparisons and brief interpretation in
[results](results.md), and setup instructions in the [repository README](../README.md).

## Research questions and working hypotheses

1. How does the benefit of point-adaptive collocation over sampling baselines
   change across solution-sharpness regimes, for solution and PDE-residual error?
2. Does adding stochastic diffusion to PACMANN improve solution and PDE-residual
   accuracy, and does that effect depend on the solution regime?

Our intuition motivates these questions; neither benefit is established.
Sharp solution gradients and coordinate gradients of the residual score are
different quantities. The study must measure solution sharpness independently
of adaptive point placement and evaluate both global and feature-region error.
Solution error and independently evaluated PDE-residual error are distinct
outcomes; improvements in one do not imply improvements in the other. Point
histories help interpret these outcomes.

Upstream reproduction serves as an implementation and reference-error check.
The main scientific objective is a controlled comparison across sharpness
regimes. Preserve upstream attribution and disclose changes, without retaining
implementation quirks that undermine matched comparisons.

## Study design principles

Use controlled comparisons with matched settings except for the variables under
study, and disclose deviations needed for upstream reproduction. Pair seeds,
initialization, and initial point designs where applicable. Separate tuning from
evaluation and freeze selected settings before evaluation, with a fair tuning
policy and disclosed costs for competing methods.

Validate reference solutions against the PDE parameters and document numerical
accuracy when generating new data. Evaluate on fixed reference sets independent
of collocation points, with metrics and model-selection rules chosen before
execution. Measure sharpness and feature regions independently of adaptive
sampling. Report repeated-seed variability, unfavorable outcomes, missing runs,
and scientifically consequential deviations. Interpret findings within the
tested problems, parameters, and evaluation conditions.

## Current development and evaluation plan

This persistent branch retains hyperparameter development. Dataset validation
lives on `dataset-validation`; `main` retains accepted code, frozen evaluation
settings, and full evaluation results. Transfer selected code and conclusions
with their source commit; do not merge entire workstreams and their artifacts.

The earlier [sigma-tuning campaign](../output/burgers/nu_0p0031830989/sigma_0/README.md)
uses the generated N1024 reference at `nu = 0.01/pi`, matched PDE
populations, and three paired development seeds per setting. All 15 planned runs
completed. The development-selected candidate is `sigma = 1e-4`, based on the
lowest mean final solution relative L2; residual error was then assessed at that
same setting. Carry this candidate to a new-seed frozen-setting evaluation at
this viscosity. It does not determine settings at other viscosities or establish
an effect across sharpness regimes. See the [results](results.md) for the paired
comparisons.

The new `nu = 0.01` development phase is a separate viscosity and uses seeds
3000–3002 to compare ordinary PACMANN with positive diffusion settings. Its
[15-run sweep](../output/burgers/nu_0p01/sigma_0/README.md) completed
without numerical failures and selected **sigma = 1e-3** by mean final solution
relative L2. The winner is interior, so no boundary expansion is needed. This
value is frozen for the separate ten-seed comparison; evaluation progress is
recorded on `main`.
Its positive-only selection rule and boundary expansion limits are recorded under
[accepted controls](#accepted-controls-and-evaluation-policy). This phase does
not revise the earlier `nu = 0.01/pi` comparison or its selected setting.

The broader study will use generated Burgers references over a viscosity range spanning
smooth, intermediate, and sharp regimes. The N1024 reference at `0.01/pi` was
accepted after validation on `dataset-validation`. The new N1024 references at
`nu = 0.01`, `0.05`, and `0.1` passed structural and loader checks; those checks
do not independently certify numerical accuracy. The approved `nu = 0.01`
campaign proceeds with that limitation. The separate nu = 0.1 development sweep
[completed all 21 runs](../output/burgers/nu_0p1/sigma_0/README.md): ordinary
PACMANN plus six positive settings, each on seeds 3000-3002. The initial positive
winner was at the lower boundary, so the approved first expansion added
sigma = 1e-7 and 1e-6. The best positive value, sigma = 1e-5, is now interior
among tested positive candidates. It was selected by mean final solution
relative L2; residual error was assessed at that same value. Freeze sigma = 1e-5
for the separate ten-seed evaluation, using the reference transferred unchanged
from accepted dataset commit dbeb289 on main. The reference passed structural
and loader checks but has no independent numerical-accuracy certification at
this viscosity. See the [results](results.md). Nu = 0.05 remains outside the
campaign scope.

The intermediate regime `nu = pi/100` (0.031415926535897934) fills the
multiplicative gap in sampled spatial gradients between `0.1` and `0.01`.
The tracked N1024 reference was restored unchanged from dataset commit
`52b9359`. Its measured gradient lies between those cases; structural and
loader checks do not independently certify its numerical accuracy.

The [three-seed sigma sweep](../output/burgers/nu_0p031415927/sigma_0/README.md)
completed all 15 planned runs without numerical failures. It selected positive
`sigma = 1e-4` by mean final solution relative L2; this value is interior among
the tested positive settings, so no expansion was required. Sigma zero had
lower mean solution error than each positive candidate but remained a
comparison baseline under the approved positive-only rule. Residual error was
assessed at the selected sigma and was slightly higher than sigma zero on
average. The small selection sample does not establish held-out performance or
a general diffusion benefit. Freeze `sigma = 1e-4` for the separate ten-seed
evaluation on seeds 4000–4009 after transferring the setting to `main`; see
the [selection results](results.md#diffusion-tuning-at-pi100).

The `nu = 0.001` regime extends the study toward a sharper
front. Use the N4096 working reference transferred unchanged from
`dataset-validation` checkpoint `41529cb`. N2048–N4096 solution disagreement
is 0.00964855% relative L2 on a dense common grid, compared with 0.261572%
for N1024–N2048. This convergence evidence supports the reference choice but
does not bound absolute error or certify temporal convergence. References may
use different solver resolutions to resolve different front widths; training
budgets and within-viscosity evaluation coordinates remain matched.
The [completed sweep](../output/burgers/nu_0p001/sigma_0/README.md) retained the
shared training settings and paired development seeds 3000–3002. Its baseline
spatial-grid check supported retaining 1,024 points: refining to 4,096 changed
solution relative L2 by 0.005708% and residual RMS by 0.051008%, both below the
predeclared 1% relative threshold. The 199 native solution times and 200 residual
midpoint times remained unchanged. This one-model check screens spatial sampling,
without certifying temporal sampling or every trained model; revisit only if
sensitivity appears or conclusions depend on differences of comparable size.

All 21 runs completed: ordinary PACMANN and six positive sigma settings, including
one lower-boundary expansion. Freeze **sigma = 1e-6**, the interior positive
candidate with the lowest mean final solution relative L2, for a separate
ten-seed evaluation on seeds 4000–4009. No further expansion is required.
Ordinary PACMANN had lower mean solution and residual error on these development
seeds, and outcomes were highly variable. The positive-only selection rule does
not require a development improvement over sigma zero. Assess residual error at
the same selected sigma; see [results](results.md). Frozen evaluations and
subsequent cross-regime analyses are maintained on `main`.

Tune diffusion separately at each viscosity using development seeds, then
freeze settings before ten-seed comparisons of fixed Hammersley, upstream random
resampling, RAD, PACMANN, and PACMANN with diffusion. Per-viscosity tuning measures
performance after local adjustment; it does not establish transfer of one fixed
sigma across regimes. Additional PDE families may follow later.

The controlled Burgers implementation loads generated references, matches PDE
populations, and evaluates final solution, residual, and constraint errors. It
includes fixed Hammersley, random resampling, RAD, PACMANN, and PACMANN with
constant diffusion. The adaptive diffusion development below extends that
comparison.

### Adaptive diffusion development

Exploratory inspection of the completed evaluations on `main` suggested that
diffusion's effect may differ between smoother solution regions and developed
steep fronts. The pattern depends on viscosity and on whether mean or typical
outcomes are considered. These observations motivate a new method-development
question: can local attenuation retain useful exploration while reducing noise
where it disrupts PACMANN? They do not establish that changing noise locally will
combine the favorable outcomes of separately trained models.

We call this method **PACMANN with adaptive diffusion**. It uses the current
PINN's spatial derivative to attenuate both coordinate-noise components, with

$$
g_\theta(x,t)=|\partial_x u_\theta(x,t)|,\qquad
g_{\mathrm{base}}=\max_x|\partial_x u_0(x)|=\pi,
$$
$$
\sigma_{\mathrm{eff}}(x,t)=
\frac{\sigma_0}{\sqrt{1+[g_\theta(x,t)/(\alpha g_{\mathrm{base}})]^2}}.
$$

The rational variance attenuation is inspired by
[Perona and Malik (1990)](https://www.sci.utah.edu/~gerig/CS7960-S2010/materials/Perona-Malik/PeronaMalik-PAMI-1990.pdf).
Its use for stochastic collocation movement is a proposed adaptation. Alpha
rescales the half-variance gradient: at `g_theta = alpha * g_base`, amplitude is
`sigma_0 / sqrt(2)`. Attenuation is continuous, without an onset cutoff. The
initial-gradient scale is fixed analytically and is not fitted from reference
solutions. The predicted gradient is recomputed at the pre-update coordinates
at every coordinate substep. Keep PACMANN drift, domain-normalized noise,
movement cadence, point budgets, and fixed constraints unchanged.

The [completed development comparison](../output/burgers/nu_0p0031830989/alpha_0p1/README.md)
calibrated separately at `nu = 0.1`, `pi/100`, `0.01`, `0.01/pi`, and `0.001`,
using `alpha = 0.1, 1, 10, 100` and development seeds 3000–3002. All 60 new
training runs completed, retaining each viscosity's previously selected positive
sigma as `sigma_0`, its reference, training schedule, and evaluation grids.
Matching archived PACMANN and constant-diffusion controls were reused after
checking saved settings, reference fingerprints, and environment provenance.
Source revisions differ because the new sampler was added separately. The
adaptive diffusion runs used an RTX 5090; earlier controls used an RTX 5070.
The campaign README records execution conditions; their timings do not isolate
the cost of adaptation.

Select alpha independently at each viscosity by the arithmetic mean final
global solution relative L2 over all three seeds. Constant diffusion is an
eligible endpoint representing `alpha → infinity`; ordinary PACMANN is a
comparison baseline. Exact ties favor constant diffusion, then larger finite
alpha. Assess residual RMS at the same selected setting and retain every seed,
including large-error outcomes. Do not select from incomplete or failed planned
comparisons. Report a finite boundary winner as the best tested setting; no
search expansion is automatic.

The [development results](results.md#adaptive-diffusion-development) select
constant diffusion at `nu = 0.1` and finite alpha values at the other four
viscosities. Solution-error improvements are not consistent across seeds or
accompanied by lower residual error in every regime. Several selected finite
settings retain nearly the full base noise amplitude. These findings do not yet
establish an advantage from local attenuation. The saved method identifier
`pacmann_sharpness_diffusion` is retained for provenance and denotes adaptive
diffusion in configurations and artifacts.

This design tests a calibration procedure applied separately to each regime,
with base sigma fixed; it does not test transfer of one alpha or joint optimality
of sigma and alpha. Attenuation also reduces the overall injected noise, so an
accuracy improvement would not isolate the benefit of spatial localization from
the benefit of reducing noise. The initial selection could favor constant
diffusion. The subsequent ten-seed evaluation at `nu = 0.01/pi`, alpha 1 is
retained on `main` at checkpoint `3966c3b` and did not show an overall improvement.
The inspected evaluation seeds motivated the method and cannot provide untouched
confirmation of adaptive diffusion.

#### Bounded alpha refinement

This procedure is transferred from accepted main checkpoint `3966c3b`.

The initial three-seed selection did not characterize the large-error outcomes
seen in the ten-seed follow-up. Refine alpha with more replication before
changing the attenuation formula or introducing a warm-up. Keep the current
controller, the previously selected base sigma, training budgets, reference data,
and evaluation policy unchanged. This is scientific development informed by
previously inspected evaluation outcomes.

| Viscosity ν | Alpha candidates | Frozen base sigma |
| --- | --- | ---: |
| 0.01/π | 0.1, 0.5, 1, 3, 10, 100 | 1e-4 |
| 0.01 | 0.1, 1, 10, 20, 50, 100 | 1e-3 |
| 0.001 | 0.1, 1, 5, 10, 20, 100 | 1e-6 |

First evaluate every candidate on the same six development seeds, 3000–3005,
reusing the three completed outcomes where scientific settings match. At each
viscosity, rank candidates by arithmetic mean final global solution relative L2.
Extend the two leading candidates with seeds 3006–3009 and select between those
two using all ten development outcomes. Other candidates retain their six-seed
screening results. Preserve every planned outcome, including large errors;
medians and paired differences describe variability without replacing the mean
selection criterion. Residual RMS uses the solution-error-selected setting.
There are 72 new screening runs and 24 additional finalist runs. No additional
ordinary PACMANN or constant-diffusion development runs are part of this phase.

Keep the accepted constant-diffusion endpoint at `nu = 0.1`, reusing its ten
evaluation outcomes. Exclude `pi/100` from this refinement and adaptive evaluation
extension while retaining its earlier results: it provides an intermediate
reference regime, with limited additional distinction for the current comparison.
Do not expand the candidate grids or change the controller within this round.

The completed refinement selected **alpha 0.5 at `nu = 0.01/pi` and alpha 20 at
both `nu = 0.01` and `0.001`**. All 72 new screening runs and 24 finalist extensions
completed with the required artifacts; archived three- and six-seed settings
were preserved. The [results](results.md#bounded-alpha-refinement) retain every
candidate, finalist, and large-error outcome. At `nu = 0.01`, alpha 20 only
narrowly led alpha 100 by ten-seed mean error. At `nu = 0.001`, neither finalist
reliably recovered the solution under the current training budget.

Freeze these selections for 30 subsequent runs on the existing paired seeds
4000–4009. Preserve the completed `nu = 0.01/pi`, alpha 1 evaluation and give
alpha 0.5 a distinct retained destination. The other methods' original outcomes
and evaluation grids remain fixed. The inspected evaluation seeds motivated
this refinement, so the subsequent comparison is an exploratory follow-up,
not untouched confirmation. Numerical failures follow the existing retention
and recovery policy; do not select a favorable subset or expand this grid.

## Accepted controls and evaluation policy

- Match interior PDE point counts from the start and keep identical boundary
  and initial-condition constraints fixed across methods. Remove the released
  implementation's method-dependent inclusion of constraints in the PDE loss.
- Match network architecture, loss weights, and optimizer stages and budgets
  across methods. Start with shared settings across viscosities; any change
  needs a stated experimental rationale. Record actual optimizer work and
  runtime, since equal training schedules do not imply equal computation.
- In the earlier `nu = 0.01/pi` tuning campaign, sigma zero was an eligible
  candidate and remains the historical comparison rule. For the `nu = 0.01`,
  `nu = 0.1`, `nu = pi/100`, and `nu = 0.001` phases, ordinary PACMANN at sigma
  zero is a comparison baseline only. Select the positive sigma with the lowest
  arithmetic mean final solution relative L2 over all three development seeds;
  exact ties go to the smaller positive sigma,
  regardless of whether sigma zero has lower error. If the winner is at either
  positive search boundary, add the approved pair of values two decades beyond
  that side and reselect over all completed positive candidates. Permit at most
  two expansion rounds, then freeze the best tested positive value and report a
  remaining boundary limitation. Evaluate residual error at that same
  solution-selected sigma; do not select a second value for residual error or
  combine outcomes into an undeclared score. Report improvements and tradeoffs
  separately.
- Evaluate solution error against validated reference values on fixed
  coordinates. Evaluate PDE-residual RMS on a common fixed interior evaluation
  set independent of point adaptation, using derivatives of the trained PINN.
  Training residuals at each method's own collocation points are diagnostics,
  not the residual comparison. Report boundary and initial-condition errors
  separately; do not normalize residual error by the zero exact residual.
- Use ordinary relative L2 and MSE on a common uniform solution grid: initially
  1,024 spatial points including the boundaries, and the 199 native uniformly
  spaced reference times through `0.99`. Interpolate the generated Chebyshev
  reference only in space using barycentric interpolation; infer the PINN
  directly at these coordinates. Count each space-time point equally. Use
  ordinary RMSE for boundary and initial-condition errors, and a fixed uniform
  interior midpoint grid for residual RMS. Check evaluation resolution before
  tuning each sharper regime.
- Define sharpness and feature regions from the reference solution independently
  of adaptive sampling. Compare method benefits across regimes using global and
  feature-region errors, rather than inferring a sharpness effect from a single
  viscosity or method ranking.
- Freeze settings before ten-seed evaluation using seeds excluded from tuning
  and previously inspected readiness runs. Pair seeds across methods and verify
  matching initial weights and point designs. Use final-model errors, retain
  individual outcomes and failures, and report means, sample variability, and
  paired comparisons. Do not retune on the final evaluation results.

## Decisions and open dependencies

- Keep the two research questions connected through a diffusion ablation and
  comparisons across regimes; a useful result for one does not require a
  positive result for the other.
- Treat tuning as scientific development and the frozen ten-seed comparisons as
  the main evaluation evidence. Engineering readiness checks are separate.
- Retain DeepXDE's batched L-BFGS driver with the approved settings. Its actual
  iteration and function-evaluation counts can exceed configured limits; record
  the executed work and keep this behavior consistent across methods.
- At `nu = 0.01/pi`, a six-model evaluation check supported uniform-grid scoring:
  moving from 1,024 to 2,048 spatial points changed relative L2 by less than
  0.003% relative, and ordinary uniform-grid scores differed from native-grid
  quadrature scores by less than 0.25% relative. This supports the simpler
  evaluation rule at this viscosity, not its adequacy for sharper solutions or
  a claim about diffusion effectiveness.
- Specify viscosities and reference-accuracy checks, evaluation coordinates and
  resolution, sharpness and feature-region definitions, point counts, training and
  tuning budgets, search stopping rules, seed lists, and failure reporting in an
  approved campaign protocol before execution. Negative or uncertain outcomes
  remain valid results within the tested scope.

## Supporting references

- [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist):
  experimental settings, reproducibility, uncertainty, and compute reporting.
- [Research-code release guidance](https://github.com/paperswithcode/releasing-research-code):
  documented training, evaluation, environments, and saved artifacts.
- [Cawley and Talbot, 2010](https://www.jmlr.org/papers/v11/cawley10a.html):
  selection bias and the distinction between selection and evaluation.
- [Sivaprasad et al., 2020](https://proceedings.mlr.press/v119/sivaprasad20a.html):
  accounting for hyperparameter tuning effort in method comparisons.
