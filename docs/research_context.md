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
histories help interpret these outcomes. Upstream reproduction checks the
implementation; the main objective is a controlled comparison across regimes.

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

## Research workstreams

Use four persistent branches, retaining each workstream's history:

- `dataset-validation`: reference generation, validation scripts, and evidence.
- `hyperparameter-tuning`: development campaigns, configurations, and selections.
- `analysis`: exploratory post-processing and reproducible comparisons awaiting
  synthesis; transfer accepted evidence to `main` when reporting the study.
- `main`: accepted implementations and conclusions, frozen evaluation settings,
  and full evaluation results.

Transfer selected code, configurations, or conclusions with the source commit.
Avoid whole-branch merges that import unrelated campaigns. Branch separation
organizes the repository; independent tuning and evaluation seeds and frozen
settings provide scientific separation.

## Reference validation and current evidence

The collaborator's Chebyshev-collocation/Radau Burgers solver provides generated
references. At viscosity `0.01/pi`, N1024 was checked against PACMANN on its
original grid and accepted for this benchmark; see the
[validation result](results.md#generated-burgers-reference-validation).
Other viscosities require their own numerical-accuracy checks.

The controlled N1024 sigma sweep completed fifteen runs over three paired
development seeds at `nu = 0.01/pi`. It selected `sigma = 1e-4` by mean final
solution relative L2, then assessed residual error at that same setting. This
candidate applies only at this viscosity; it does not select settings for other
viscosities. See the [development result](results.md#n1024-diffusion-development-selection).
Earlier pilot and tuning artifacts remain in Git history or on
`hyperparameter-tuning`.

The [first frozen-setting evaluation](../output/burgers/burgers_nu_0p0031830989_10seed/README.md)
completed all 50 planned runs across five methods and ten independent paired
evaluation seeds at this viscosity. The selected diffusion candidate did not
improve mean solution or residual error over PACMANN; see the
[evaluation results](results.md#frozen-n1024-ten-seed-evaluation). This evaluates
the development selection on new seeds before expansion across viscosity regimes.
It does not establish how method benefits change with sharpness. The campaign
README records the execution and timing conditions.

At `nu = 0.01`, a separate three-seed development sweep completed all 15 planned
runs and selected **sigma = 1e-3**. The winner is inside the tested positive range,
so no search expansion is needed. The accepted conclusion comes from
`hyperparameter-tuning` commit `2baa9dd`; its artifacts remain on that branch at
`output/burgers/burgers_nu_0p01_sigma_*/`. See the
[selection result](results.md#diffusion-development-selection-at-nu-001).
The separate [ten-seed evaluation](../output/burgers/burgers_nu_0p01_10seed/README.md)
completed all 50 planned runs across the five methods. All use seeds 4000–4009,
with the earlier campaign's training and evaluation controls and the separately
selected sigma. See the [evaluation results](results.md#frozen-evaluation-at-nu-001).

Generated N1024 references at `nu = 0.01`, `0.05`, and `0.1` passed structural
and loader checks. These checks do not independently certify numerical accuracy
at those viscosities. The `nu = 0.01` evaluation proceeded with that limitation.
The separate `nu = 0.1` development sweep completed 21 runs, including one
approved lower-boundary expansion, and selected the positive `sigma = 1e-5` by
mean final solution relative L2. Its accepted results and artifacts are on
[`hyperparameter-tuning`](https://github.com/hierr/pinn-collocation-dynamics/commit/1968b350a5d44adc9180782406357c2c8763be92),
using training source commit
[`0948ad9`](https://github.com/hierr/pinn-collocation-dynamics/commit/0948ad936fb32502c19f0b174572866799ca1285).
The subsequent frozen five-method evaluation completed all 50 runs on paired
seeds 4000–4009 at the selected sigma. Diffusion had lower mean solution and
residual errors than PACMANN without diffusion, improving in seven of ten pairs
for each metric; this is evidence for the tested setting, not a general
diffusion benefit. Runs record source revision
[`e261b37`](https://github.com/hierr/pinn-collocation-dynamics/commit/e261b3720062491aad5898603a0d6b3826211dfe).
The N1024 reference passed structural and loader checks but has no independent
numerical-accuracy certification at this viscosity. See the
[frozen evaluation results](results.md#frozen-evaluation-at-nu-01) and
[campaign protocol](../output/burgers/burgers_nu_0p1_10seed/README.md).
The `nu = 0.05` reference has no approved PINN campaign.

## Parameterized sharpness study

The core Burgers comparison uses viscosities `0.1`, `pi/100`, `0.01`, and
`0.01/pi`, with an approved sharper extension at `0.001`, to span relatively
smooth through sharply varying solutions within this study. Tune diffusion
separately at each viscosity with development seeds,
then freeze settings before ten-seed comparisons of fixed Hammersley, upstream
random resampling, RAD, PACMANN, and PACMANN with diffusion. Retain the reference
accuracy limitations described above. Other PDE families can follow later.

The `pi/100` case was added after inspecting the existing reference profiles
to fill the spatial-gradient gap between `0.1` and `0.01`. Its N1024 reference
originates at dataset commit `52b9359` and was transferred unchanged from
`hyperparameter-tuning` commit `cb6c6e8`, which retains the tuning protocol.
Structural, constraint, and loader checks passed; these checks do not
independently certify numerical accuracy. The three-seed sigma sweep selected
positive `sigma = 1e-4` by mean final solution relative L2. This value was
interior among tested positive candidates, so no expansion was required.
Sigma zero had lower mean solution error, but remained a comparison baseline
under the positive-only selection rule. Residual error was assessed at the
selected value and did not select a separate sigma. See the
[selection results](results.md#diffusion-selection-at-pi100) and the
[frozen ten-seed protocol](../output/burgers/burgers_nu_0p031415927_10seed/README.md).
The frozen five-method comparison completed all 50 runs on paired seeds
4000–4009, separate from the tuning seeds. Fixed Hammersley had the lowest mean
solution and residual errors. Diffusion lowered PACMANN's mean solution error
but raised its mean residual; see the
[evaluation results](results.md#frozen-evaluation-at-pi100).

The `nu = 0.001` extension uses the N4096 working reference accepted at
`dataset-validation` checkpoint `41529cb`. N2048–N4096 solution disagreement
is 0.00964855% relative L2 on a dense common grid. This supports the reference
choice without bounding absolute error or certifying temporal convergence.
Different reference resolutions resolve different front widths without
changing training budgets; all methods within a viscosity share the same
reference and evaluation coordinates.

The completed 21-run development sweep on seeds 3000–3002 selected positive
**sigma = 1e-6**, including one lower-boundary expansion. This value is interior
among tested positive candidates, so no further expansion is required. Sigma
zero had lower mean solution and residual error, with large seed variability;
the positive-only rule still selects `1e-6` for the diffusion ablation. The
accepted decision and reference are transferred from `hyperparameter-tuning`
checkpoint `56ea078`; full tuning artifacts remain on that branch. See the
[selection result](results.md#diffusion-selection-at-nu-0001).

The development baseline's spatial-grid check supported retaining 1,024 points:
refining to 4,096 changed solution relative L2 by 0.005708% and residual RMS by
0.051008%, below the predeclared 1% relative threshold. The 199 native solution
times and 200 residual midpoint times remain unchanged. This one-model check
does not certify temporal resolution or every trained model. The
[completed ten-seed evaluation](../output/burgers/burgers_nu_0p001_10seed/README.md)
retains all 50 runs on held-out seeds 4000–4009. Under the shared fixed training
budget, all methods have large global solution errors. Random resampling has
the lowest mean solution and residual errors; diffusion raises both means
relative to ordinary PACMANN. See the [evaluation results](results.md#frozen-evaluation-at-nu-0001).
These global outcomes do not establish a sharpness benefit or resolve the
unmeasured feature-region question. Retain the outcomes and limitations without
retuning on evaluation seeds.

This design tests performance after local tuning at each viscosity. It does not
test transfer of one fixed sigma across the range. Disclose tuning costs and
apply a fair tuning policy for competing methods. A ranking at one viscosity
alone does not answer how relative benefit changes with sharpness.

The five campaign protocols fix the viscosities, tuning decisions, evaluation
seeds, point populations, and training budgets. Each later protocol retains
those controls with its development-selected diffusion coefficient frozen.
The controlled study matches interior PDE populations and fixed constraints
across methods, while retaining
the shared upstream optimizer schedule and its L-BFGS stopping behavior.
The accepted [cross-regime comparison](results.md#comparison-across-five-burgers-regimes)
uses all 250 final-model outcomes from the five completed viscosities. The
conditional temporal evidence at `nu=0.01/pi` motivates the
[spatially localized evaluation](#motivation-for-spatially-localized-evaluation)
described below; feature-region error analysis remains unperformed. The sharper
`nu=0.001` case has large errors across methods and does not extend that favorable
typical-accuracy finding. This is a stopping point for the current global and
physical-time comparison, not a reason to retune on evaluation outcomes.

The trainer loads the generated reference selected by YAML and keeps training
separate from final-checkpoint evaluation. Fixed Hammersley, upstream random
resampling, RAD, PACMANN-Adam, and PACMANN with diffusion are implemented.
The template retains upstream RAD settings rather than separately tuning RAD;
the final protocol must disclose this tuning policy and the methods' costs.
Reference characterization below describes the selected regimes; feature-region
error evaluation remains future work. The general settings template is not an
approved campaign.

Accepted training and evaluation changes were transferred from `59e2de8`, with
plot improvements from `95c02f8`. Tuning evidence remains on its development
branch; these transfers do not import its campaigns.

### Planned adaptive diffusion follow-up

The initial follow-up adds PACMANN with adaptive diffusion on the existing
evaluation seeds 4000–4009, with alpha selected separately on development seeds
3000–3002 in `hyperparameter-tuning` checkpoint `42bce04`. This extends the paired
comparison using the frozen training and scoring settings. The inspected earlier
outcomes motivated the method, so this is a follow-up on previously observed
seeds, not an untouched confirmation. Retain the other methods' original runs.

The implementation is transferred from development source `4b64662` as
`PacmannAdaptiveDiffusion`, with configuration identifier
`pacmann_adaptive_diffusion`. The development branch retains its historical
`PacmannSharpnessDiffusion` / `pacmann_sharpness_diffusion` identifiers and
artifacts. Only the names change in this transfer, not the numerical rule:

$$
g_\theta(x,t)=|\partial_x u_\theta(x,t)|,\qquad
g_{\mathrm{base}}=\max_x|\partial_x u_0(x)|=\pi,\qquad
\sigma_{\mathrm{eff}}(x,t)=
\frac{\sigma_0}{\sqrt{1+[g_\theta(x,t)/(\alpha g_{\mathrm{base}})]^2}}.
$$

The rational variance attenuation is inspired by
[Perona and Malik (1990)](https://www.sci.utah.edu/~gerig/CS7960-S2010/materials/Perona-Malik/PeronaMalik-PAMI-1990.pdf);
the PINN sensor and collocation application are proposed adaptations. This
square-root factor scales noise amplitude in both coordinates; at
`g_theta = alpha * g_base`, variance is half its base value. Recompute it from
the current PINN before each coordinate substep. Preserve PACMANN's drift,
domain-normalized Gaussian noise, seeded stream, cadence, and fixed constraints.

| Viscosity ν | Frozen base sigma | Initial three-seed alpha |
| --- | ---: | ---: |
| π/100 | 1e-4 | 10 |
| 0.01 | 1e-3 | 100 |
| 0.01/π | 1e-4 | 1 |
| 0.001 | 1e-6 | 10 |

Alpha was selected by arithmetic mean final global solution relative L2 over
all three development seeds, with constant diffusion eligible as alpha → infinity.
Residual error is evaluated at that same selected setting, without retuning.
These selections do not establish a benefit from local suppression: several
selected settings retain nearly the full base noise amplitude. Attenuation also
reduces total injected noise, so a benefit would not isolate spatial localization
from that reduction. Alpha 100 at ν = 0.01 is the best tested finite boundary
setting; no further search expansion is part of this evaluation.

The initial setup defined 40 new runs: ten seeds at each of `pi/100`, `0.01`, `0.01/pi`, and
`0.001`. At `nu = 0.1`, selection returned constant diffusion, the infinite-alpha
endpoint; reuse its ten existing outcomes explicitly rather than duplicate them
as a distinct adaptive method. Add the new results under
`output/burgers/burgers_nu_<value>_10seed/pacmann_adaptive_diffusion/`.

Use an RTX 5090 for the new runs. A later matched batch of adaptive diffusion on
the RTX 5070, with the same settings and ten-way seed concurrency as the earlier
evaluation, will assess timing under comparable hardware conditions. Until that
check, keep timings separate by GPU. A check on one workload does not establish
a universal timing conversion across methods or viscosity regimes. The
ten `nu = 0.01/pi` runs completed at alpha 1 and do not show an overall benefit.
The other initially prepared batches are superseded by the refinement below;
the later timing check remains pending. The
[shared extension protocol](../output/burgers/burgers_nu_0p031415927_10seed/README.md#adaptive-diffusion-extension)
records the initial reproduction instructions and reporting procedure.

#### Bounded alpha refinement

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

The refinement completed all **96 new development runs** at
`hyperparameter-tuning` checkpoint `137a091`, retaining the 36 matching earlier
outcomes and all archived seed rosters. The accepted selections are:

| Viscosity ν | Frozen base sigma | Selected alpha |
| --- | ---: | ---: |
| 0.01/π | 1e-4 | 0.5 |
| 0.01 | 1e-3 | 20 |
| 0.001 | 1e-6 | 20 |

At `nu = 0.01`, alpha 20 narrowly led alpha 100 after extension to ten seeds.
At `nu = 0.001`, large and variable errors remain despite selecting the lower
finalist mean. See the [accepted development results](results.md#bounded-alpha-refinement).
No controller change or further candidate expansion is part of this round.

The [frozen follow-up](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/README.md)
completed **30 runs on paired evaluation seeds 4000–4009**, recording training
revision `a77af26`. At `nu = 0.01` and `0.001`, adaptive results extend the existing
campaigns. At `nu = 0.01/pi`, alpha 0.5 uses the distinct
`burgers_nu_0p0031830989_alpha_0p5_10seed` campaign; the completed alpha 1 batch
remains retained. Other methods' original outcomes, fixed grids, and training
settings are unchanged.

At `nu = 0.01/pi`, the refined setting has the lowest observed mean solution and
residual errors, without the earlier large-error tail in these ten outcomes.
It improves both metrics against fixed Hammersley in all ten paired seeds,
but does not improve every pair against PACMANN or constant diffusion. At
`nu = 0.01`, constant diffusion retains slightly lower means; at `nu = 0.001`,
large solution errors persist and residual RMS is higher with adaptation.
The [results](results.md#refined-adaptive-diffusion-evaluation) support a
conditional benefit in the tested intermediate-sharp regime, rather than
general superiority or established stability. The already inspected evaluation
seeds make this an exploratory follow-up rather than untouched confirmation;
the comparisons do not isolate spatial localization from changing total noise.
All planned outcomes are retained. This closes the accepted refinement round;
further controller changes or experiments require a new scientific decision.

### Reference characterization and regime coverage

This characterization was formalized after the initial campaigns, using only
the reference solutions. It describes the accepted coverage without changing
the frozen training settings, model-selection rules, or error metrics.

Use the campaign domain `[-1, 1] × [0, 0.99]`, with the native
Chebyshev-Lobatto spatial nodes (1,025 for the first four references; 4,097 at
`nu=0.001`) and 199 saved times at spacing `0.005`.
Differentiate each snapshot's Chebyshev interpolant in space and define

$$
g_\nu(t_j) = \max_i |\partial_x u_\nu(x_i,t_j)|,
\qquad G_\nu = \max_j g_\nu(t_j).
$$

Also record the sampled time of the peak and the solution amplitude
`max_i |u(x_i,t_peak)|` at that time. Maxima are evaluated at the native nodes
and saved times. They are numerical descriptors, not bounds on continuous
maxima or an independent certification of reference or derivative accuracy.
The common initial condition `-sin(pi*x)` has maximum spatial gradient `pi`.

| Viscosity | Relative regime | Peak gradient G | Peak time | Amplitude at peak |
| --- | --- | ---: | ---: | ---: |
| 0.1 | Relatively smooth | 4.211 | 0.240 | 0.7836 |
| pi/100 | Intermediate | 11.873 | 0.515 | 0.8228 |
| 0.01 | Steep | 44.566 | 0.540 | 0.9307 |
| 0.01/pi | Sharper | 151.933 | 0.510 | 0.9813 |
| 0.001 | Steepest tested | 494.986 | 0.505 | 0.9944 |

![Maximum spatial gradient over time for the five Burgers references](figures/burgers_reference_regimes.png)

The reference solution slices below use the same times as the run diagnostics
(`0.25`, `0.50`, `0.75`, and `0.99`), with shared axes and time colors.

![Burgers reference solution slices for the five viscosities](figures/burgers_reference_slices.png)

Regime labels are relative to this comparison. Viscosity also changes amplitude
and temporal evolution, so performance differences across these cases cannot be
attributed solely to sharpness.

The five-reference characterization includes the sharper `nu=0.001` extension
with its separate reference-refinement evidence. It does not change the shared
training or evaluation grids. Keep `nu=0.05` outside the core comparison.
Further viscosity selection
requires a specific coverage objective and protocol approval.

Reproduce the table's numerical descriptors and both figures from the repository
root using the [documented environment](../README.md#setup-and-execution):

```sh
venv/bin/python -m scripts.analysis.characterize_burgers_references
```

The [script](../scripts/analysis/characterize_burgers_references.py) reads
the reference paths and domains from the five campaign YAMLs. It prints the
descriptors and writes the two complete figures, plus presentation selections
under `docs/presentation/figures/` that omit `pi/100` pending slide review.
It does not modify datasets or campaign artifacts.

### Motivation for spatially localized evaluation

Post hoc [physical-time comparisons](results.md#exploratory-temporal-evidence-at-nu-001pi)
at `nu = 0.01/pi` show a conditional accuracy benefit: PACMANN has lower typical
solution errors than the sampling baselines during the developed steep-front
regime. Large-error runs still make its mean performance poor. The observation
is consistent with the first research question's sharpness hypothesis, but
whole-domain time-slice errors cannot identify where the benefit occurs or
establish its cause. It does not establish a diffusion benefit.

This motivates a bounded spatial comparison using the retained final models
across the selected viscosities. Define the front region from reference
solution properties independently of method errors and collocation positions.
Compare errors inside that region and in its complement, retaining all paired
seeds and reporting typical accuracy and unfavorable outcomes alongside global
metrics. The decision is whether the observed benefit is concentrated in the
steep spatial region. Region definitions, regional solution and residual
metrics, and comparison rules remain to be agreed before execution. Disclose
that the analysis was motivated by inspected outcomes; it does not change the
frozen global evaluation or model-selection rules.

## Accepted controls and evaluation policy

- Match interior PDE point counts from the start and keep identical boundary
  and initial-condition constraints fixed across methods. Remove the released
  implementation's method-dependent inclusion of constraints in the PDE loss.
- Match network architecture, loss weights, and optimizer stages and budgets
  across methods. Start with shared settings across viscosities; any change
  needs a stated experimental rationale. Record actual optimizer work and
  runtime, since equal training schedules do not imply equal computation.
- The earlier `nu = 0.01/pi` tuning included zero as an eligible candidate.
  For later development phases, ordinary PACMANN at zero is a comparison baseline
  only. Select the positive sigma with the lowest arithmetic mean final solution
  relative L2 over all three development seeds; exact ties favor the smaller
  positive sigma, even if zero outperforms every positive setting. A positive
  boundary winner triggers two additional values extending the search two
  decades on that side, with at most two expansion rounds. Then freeze the best
  tested positive sigma and disclose any remaining boundary limitation.
  Evaluate residual error at the same solution-selected sigma; do not select a
  second value for residual error or combine outcomes into an undeclared score.
  Report improvements and tradeoffs separately.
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
- At `nu = 0.01`, the completed ten-seed evaluation observed lower mean
  solution and residual errors for the selected `sigma = 1e-3` than for
  PACMANN without diffusion, with improvements in seven and nine paired seeds,
  respectively. This is setting-specific evidence on a generated reference
  without independent numerical-accuracy certification; it does not establish
  a sharpness effect. See the [results](results.md#frozen-evaluation-at-nu-001).
- Retain DeepXDE 1.14's existing L-BFGS driver for the first frozen comparison,
  matching the procedure used for sigma selection. It may exceed the configured
  stage iteration and function-evaluation limits; report actual iterations,
  function evaluations, and runtime rather than claiming identical computation.
  A strict-cap change would require reviewing tuning under that changed training
  procedure.
- At `nu = 0.01/pi`, doubling the solution grid from 1,024 to 2,048 spatial
  points changed relative L2 by less than 0.003% relative in a six-model check.
  Uniform-grid and native-grid quadrature scores differed by less than 0.25%
  relative. Recheck resolution for sharper regimes.
- Complete feature-region definitions and the cross-regime analysis before
  making broader sharpness claims. Retain reference-accuracy limitations and
  seek approval for extensions beyond the five selected viscosities. Negative or
  uncertain outcomes remain valid results within the tested scope.

## Supporting references

- [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist):
  experimental settings, reproducibility, uncertainty, and compute reporting.
- [Research-code release guidance](https://github.com/paperswithcode/releasing-research-code):
  documented training, evaluation, environments, and saved artifacts.
- [Cawley and Talbot, 2010](https://www.jmlr.org/papers/v11/cawley10a.html):
  selection bias and the distinction between selection and evaluation.
- [Sivaprasad et al., 2020](https://proceedings.mlr.press/v119/sivaprasad20a.html):
  accounting for hyperparameter tuning effort in method comparisons.
