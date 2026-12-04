# Peer review 2: adaptive diffusion

We investigate how the locations of PDE collocation points affect PINN accuracy,
particularly when the solution develops steep spatial gradients. Our comparison
uses viscous Burgers at several viscosities, with the network, training schedule,
and point budgets held fixed across sampling methods.

The first part of the study introduced **constant Gaussian point diffusion** as
our modification of PACMANN [2](#references). We compared our modification with original PACMANN, fixed
Hammersley [6](#references), random resampling, and RAD [3](#references).

This submission adds **adaptive diffusion**: the noise we introduced is reduced
where the current network predicts a steep spatial gradient. This guide explains
the rationale, implementation, parameter selection, and evaluation of that change.
The [README](../README.md) provides setup commands, and [results](results.md)
contains the numerical comparisons.

## Questions and problem

The study addresses two questions:

1. Do methods that adapt collocation-point locations become more useful as the
   solution develops steeper gradients?
2. Does adding diffusion improve PACMANN, and does controlling that diffusion
   with the predicted solution gradient improve the outcome further?

We use the one-dimensional viscous Burgers problem,

$$
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}
-\nu\frac{\partial^2u}{\partial x^2}=0,
\qquad (x,t)\in[-1,1]\times[0,0.99],
$$

with $u(x,0)=-\sin(\pi x)$ and $u(-1,t)=u(1,t)=0$. The PINN [1](#references)
is trained using the PDE and these initial and boundary conditions. Numerical
reference solutions are used for evaluation only.

We vary viscosity over $0.1$, $\pi/100$, $0.01$, $0.01/\pi$, and $0.001$.
Lower viscosity produces sharper fronts in this problem. The largest sampled
reference slopes are approximately 4.21, 11.87, 44.57, 151.93, and 494.99,
respectively. Viscosity also changes amplitude and temporal evolution, so this
is a comparison across solution regimes rather than an isolated change in
maximum gradient alone.

![Reference solution profiles](figures/burgers_reference_slices.png)

The figure shows four of the regimes. The intermediate $\pi/100$ case remains
in the original five-method comparison but was not included in the adaptive
extension.

## Collocation methods

All methods start with the same interior Hammersley design and use the same
number of PDE points. They differ in whether those points are kept, replaced,
or moved during training. Initial and boundary constraint points remain fixed.

| Method | What changes during training |
| --- | --- |
| Fixed Hammersley | Keep the initial low-discrepancy point set. |
| Random resampling | Replace the interior population with fresh uniform pseudorandom points. |
| RAD: residual-based adaptive distribution | Sample a new population preferentially from candidate points with larger residuals. |
| PACMANN-Adam | Move the existing points using coordinate-Adam ascent on squared residual. |
| PACMANN + constant diffusion | Our first modification: add Gaussian perturbations to the coordinate-Adam motion. |
| PACMANN + adaptive diffusion | Our second modification: reduce that added noise according to the predicted spatial solution gradient. |

For PACMANN, the quantity driving point motion is
$\nabla_{(x,t)}r_\theta^2$, where $r_\theta$ is the Burgers residual of the current
network. Network weights are held fixed while coordinates are updated. We use
15 coordinate-Adam substeps per movement event, with fresh moments at each
event, following the released Burgers implementation. Points that leave the
domain are replaced uniformly after the final substep. This replacement is
part of original PACMANN and is separate from our added Gaussian perturbations.

RAD scores 100,000 fresh candidates and selects without replacement, using
weights $|r|/\mathrm{mean}(|r|)+1$. Both residual-based selection and
coordinate-gradient motion therefore respond to PDE error, but they update the
point population in different ways. Updating methods act every 50 network Adam
iterations and do not change the total point budget.

### Constant Gaussian diffusion

In our first modification, each of the $K=15$ coordinate substeps adds

$$
\Delta z_{\mathrm{noise}}=
\frac{\sigma_0}{\sqrt{K}}\mathrm{Diag}(L_x,L_t)\xi_k,
\qquad \xi_k\sim\mathcal{N}(0,I_2),\qquad (L_x,L_t)=(2,0.99).
$$

The domain widths scale the two coordinate perturbations. For independent
constant-amplitude increments, the $1/\sqrt{K}$ factor keeps their accumulated
normalized variance independent of the number of substeps. Actual point motion
also includes coordinate-Adam ascent and replacement of escaped points.

The coefficient $\sigma_0$ controls sampling noise. It is distinct from the
physical viscosity $\nu$, which remains fixed within each Burgers problem.
Setting $\sigma_0=0$ recovers ordinary PACMANN's coordinate motion.

### Why make the diffusion adaptive?

In the original comparison, the final-model error profiles suggested different
effects at different physical times. At $\nu=0.01/\pi$, ordinary PACMANN had
favorable median solution errors after the steep front developed, while
constant diffusion could be more favorable earlier. In smoother regimes,
constant diffusion sometimes improved on ordinary PACMANN.

This motivated a specific hypothesis: keeping more noise in smooth regions and
reducing it near a steep front might combine useful aspects of the two methods.
The observation compares separately trained models, so it does not establish
that such a local controller will work. The adaptive experiment tests that idea.

We use the predicted solution gradient as the local signal. This differs from
the residual gradient used for PACMANN's ascent. The numerical reference is not
used to decide where to suppress noise.

### Adaptive diffusion rule

The attenuation function is inspired by the gradient-dependent conductivity in
Perona–Malik image diffusion [5](#references). We adapt that functional shape
to sampling noise, using the PINN's spatial solution gradient.

First, normalize the gradient by a scale known from the initial condition:

$$
g_{\mathrm{base}}=
\max_x\left|\frac{\partial u(x,0)}{\partial x}\right|=\pi,
\qquad
s_\theta(z)=\frac{|\partial u_\theta(z)/\partial x|}{g_{\mathrm{base}}}.
$$

We then define a variance multiplier

$$
c(s)=\frac{1}{1+(s/\alpha)^2},\qquad \alpha>0,
$$

and modify the Gaussian displacement to

$$
\Delta z_{\mathrm{noise}}=
\frac{\sigma_0}{\sqrt{K}}\sqrt{c(s_\theta(z_k))}
\mathrm{Diag}(L_x,L_t)\xi_k.
$$

Here $\sigma_0$ sets the base noise amplitude and $\alpha$ controls how strongly
the gradient suppresses it. For a given predicted gradient, smaller $\alpha$
means stronger suppression; larger $\alpha$ brings the method closer to constant
diffusion. The code and configurations call this parameter `alpha`; the
presentation denotes the same normalized-gradient parameter by kappa.

The square root makes $c$ a variance factor. When the predicted gradient reaches
$\alpha g_{\mathrm{base}}$, variance is halved and amplitude is multiplied by
$1/\sqrt{2}$. Suppression is gradual, without a hard cutoff. The gradient and
multiplier are recomputed before every coordinate substep. Both $\sigma_0$ and
$\alpha$ are selected in development runs and held fixed during the subsequent
training comparisons.

The controller follows the current prediction. If the predicted front is
misplaced, suppression can also occur in the wrong location. Moreover,
attenuation changes both the spatial distribution and total amount of noise.
Our experiment does not isolate those two effects.

## Study design

We first compared fixed Hammersley, random resampling, RAD, original PACMANN,
and PACMANN with constant diffusion at each of the five viscosities. Each method
was trained ten times per viscosity. Methods were paired by random seed: within
a repetition, they started from matching network weights, interior points, and
initial/boundary constraints.
This gives matched starting conditions for comparing sampling strategies.

We then evaluated adaptive diffusion at $\nu=0.01/\pi$, $0.01$, and $0.001$,
using the parameter-selection procedure described below. At each viscosity, we
trained it with the same ten evaluation seeds and training settings used for
the earlier methods, and compared it against their completed outcomes.

At $\nu=0.1$, development selected constant diffusion, which is the
$\alpha\to\infty$ limit of the adaptive rule. We therefore use the existing
constant-diffusion results for that choice. The intermediate $\pi/100$ case was
not included in the adaptive extension. Its original five-method results remain
available. Every planned evaluation outcome is retained in the summaries,
including runs with very large errors.

### Common training settings

| Item | Setting shared across sampling methods |
| --- | --- |
| Network | Four 64-neuron tanh hidden layers, Glorot normal initialization, float64 |
| Training points | 2,500 interior PDE points, 80 boundary constraints, 160 initial constraints |
| Network optimization | Five phases, each with 7,000 Adam steps at 1e-3 followed by L-BFGS with nominal maxiter 3,000 and maxfun 3,750 |
| Point updates | During Adam only; all point locations remain fixed during L-BFGS |
| Repetitions | Ten paired evaluation seeds, 4000–4009, with all outcomes included |

The implementation uses DeepXDE [4](#references) with PyTorch and starts from
the released PACMANN code. Our controlled study uses generated references,
matched PDE populations, final-checkpoint evaluation, and retention of
unfavorable outcomes. These choices differ from parts of the published benchmark;
we do not claim reproduction of its error tables. The
[source provenance](../references/upstream.md) records the differences.

### Reference solutions and evaluation

We generated numerical references with Chebyshev spatial collocation and Radau
time integration. The spatial polynomial degree is $N=1024$ for the first four
viscosities and $N=4096$ for $\nu=0.001$, where the front is sharper. These
references provide evaluation targets only.

At $\nu=0.01/\pi$, comparison with the available upstream reference gave a
relative L2 disagreement of 0.000319%. At $\nu=0.001$, comparison between
$N=2048$ and $N=4096$ gave 0.00965%. These checks support the chosen references
within their scope; they do not certify absolute accuracy at every viscosity.

We evaluate the **final model after the complete training schedule**, rather
than selecting an intermediate checkpoint with a favorable error:

- **Solution error:** relative L2 over a common grid of 1,024 uniform spatial
  points and 199 reference times. Reference values are interpolated in space
  onto this grid. Scores are reported as percentages.
- **PDE error:** residual RMS on a separate, fixed 1,024-by-200 midpoint grid.
  The same evaluation grid is used across methods, rather than evaluating each
  method only at the points it selected for training.
- **Constraint errors:** initial and boundary RMSE, retained alongside the two
  main error measures.

The physical-time plots evaluate each final model at different PDE times. They
are not training-progress curves. A model's global solution L2 is computed over
the complete space-time grid; the temporal profiles instead show a spatial
relative L2 at each time.

Across repetitions, we report full-seed means, sample standard deviations,
medians, and paired method comparisons. Means remain the primary summaries.
Medians help show whether a mean is dominated by a few very inaccurate runs.
Supplementary trimmed means in campaign tables do not replace the primary
summaries or remove seeds from paired comparisons.

### Parameter selection for constant diffusion

We selected $\sigma_0$ separately for each viscosity. Candidate amplitudes were
compared by mean final solution L2 over three development seeds, distinct from
the evaluation seeds. The selected amplitude was then fixed for the five-method
comparison and subsequently kept fixed while developing adaptive diffusion.

Zero noise was eligible during selection at $\nu=0.01/\pi$. At the other
viscosities, selection was among positive amplitudes, with ordinary PACMANN
retained as the zero-noise comparison. Thus, a selected positive amplitude was
not required to outperform zero. Other samplers retained upstream settings
rather than receiving an equivalent local tuning effort.

### Adaptive-diffusion development

Our first alpha selection also used three development seeds. The resulting
choice $\alpha=1$ at $\nu=0.01/\pi$ gave poor results when evaluated on ten seeds.
We retained those outcomes and revisited parameter selection with more
repetitions, keeping the controller equation, base noise amplitude, references,
and training and evaluation settings unchanged.

The revised selection procedure was:

1. Test six candidate alpha values at each of the three viscosities, using the
   same six development seeds, 3000–3005.
2. Rank candidates by mean final solution L2 and extend the two leading
   candidates to ten development seeds by adding 3006–3009.
3. Select the lower ten-seed mean, with exact ties favoring larger alpha.
4. Fix the selected value and train adaptive diffusion on the evaluation seeds
   4000–4009. Use this same setting to evaluate residual error, without retuning
   for that metric.

| Viscosity | Base sigma0 | Selected adaptive setting |
| --- | ---: | --- |
| 0.1 | 1e-5 | Constant diffusion, the alpha-to-infinity limit |
| pi/100 | 1e-4 | Not included in the adaptive extension |
| 0.01 | 1e-3 | alpha = 20 |
| 0.01/pi | 1e-4 | alpha = 0.5 |
| 0.001 | 1e-6 | alpha = 20 |

The [tuning checkpoint](https://github.com/hierr/pinn-collocation-dynamics/tree/137a091)
contains the candidate grids and development results. The unchanged pi/100
configuration includes an adaptive entry prepared earlier, but that setting
was never evaluated.

Although development and evaluation use different seeds, this revision was
motivated by evaluation results we had already inspected. Reusing the same
evaluation seeds therefore provides an exploratory follow-up, not a fresh,
untouched test of the method. Increasing development replication does not remove
that limitation.

### Experimental pipeline

The complete procedure is:

1. Generate numerical references and check their accuracy and the evaluation
   grids.
2. Select constant-diffusion amplitudes using development runs.
3. Compare the four existing strategies and our constant-diffusion modification
   on ten paired seeds per viscosity.
4. Use the observed results to motivate the local noise controller, then select
   its alpha values in development runs.
5. Evaluate the selected adaptive settings against the existing methods and
   compare final errors, paired outcomes, and physical-time profiles.

Dataset generation and validation are retained on
[dataset-validation](https://github.com/hierr/pinn-collocation-dynamics/tree/dataset-validation),
and parameter development on
[hyperparameter-tuning](https://github.com/hierr/pinn-collocation-dynamics/tree/hyperparameter-tuning).
The [fixed research checkpoint](https://github.com/hierr/pinn-collocation-dynamics/tree/6a6a4fbb)
contains complete artifacts and full campaign execution code. The
[artifact dictionary](output_format.md) describes which files this compact
submission retains.

### Execution conditions

The five-method comparison used an RTX 5070 (12 GB), with ten concurrent seed
processes per method and sequential method batches. The adaptive extension used
two RTX 5090s: ten concurrent seeds for $\nu=0.01/\pi$ on one GPU, and overlapping
ten-seed batches for $\nu=0.01$ and $0.001$ on the other. Each worker used one
numerical CPU thread.

The recorded training times reflect these different GPUs and sharing conditions.
They cannot be compared directly as isolated sampler overhead. A matched timing
comparison on the original GPU has not been performed.

## Findings and interpretation

At **$\nu=0.01/\pi$**, adaptive diffusion with $\alpha=0.5$ has mean solution L2
**0.09040%**, compared with **11.913%** for ordinary PACMANN and **12.729%** for
constant diffusion. However, its median is **0.06735%**, slightly higher than
ordinary PACMANN's **0.05659%**. It improves solution error in five of ten paired
runs against either comparator.

The favorable mean reflects the absence of the very large errors seen in the
comparator methods in this set of runs. It does not demonstrate an improvement
in typical accuracy over PACMANN, or establish a lower probability of very
inaccurate outcomes in future runs.

At **$\nu=0.01$**, adaptive diffusion improves means over ordinary PACMANN, but
constant diffusion has slightly lower means. At **$\nu=0.001$**, errors remain
large and adaptive diffusion has higher residual RMS than constant diffusion.
The results therefore do not show a consistent benefit across regimes. The
[results document](results.md) provides the numerical tables and figures,
including the initial alpha-1 outcome.

The main interpretation limits are the already inspected evaluation seeds,
per-viscosity tuning with unequal tuning effort across samplers, and the use of
one PDE family. Changing viscosity also changes properties besides sharpness.
Finally, attenuation reduces total noise as well as changing where it is
applied, so a favorable comparison cannot be attributed to spatial control alone.

## Reading the implementation

For a code review, start with [the short-demo configuration](../config/peer_review.yaml)
and follow this route:

1. [Demo runner](../scripts/run_peer_review.py): selects one configured method
   and seed, trains it, and evaluates its final model.
2. [Training](../src/train.py): initializes the model and points, constructs the
   selected sampler, and runs the explicit Adam/L-BFGS phases.
3. [Burgers definition](../src/burgers.py): defines the residual and constraints,
   checks the reference, and interpolates evaluation targets.
4. [Sampling](../src/sampling.py): compare `PacmannAdam`, `PacmannDiffusion`, and
   `PacmannAdaptiveDiffusion`. The added noise and its local multiplier are
   implemented directly in their coordinate-update loops.
5. [Evaluation](../scripts/post_processing/analyze_burgers.py): computes final
   solution, residual, and constraint errors and generates diagnostics.
6. [Artifacts](../src/artifacts.py): saves settings, provenance, weights, and
   points, with protection against overwriting a previous run.

## Inspecting the saved examples

Two complete runs at $\nu=0.01/\pi$ illustrate the outputs. Both use the first
planned evaluation seed, 4000:

| Example | Final solution L2 (%) | Complete artifacts |
| --- | ---: | --- |
| Ordinary PACMANN | 0.04541 | [Run directory](../output/burgers/burgers_nu_0p0031830989_10seed/pacmann_adam/seed_4000/) |
| Adaptive diffusion, alpha = 0.5 | 0.05749 | [Run directory](../output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed/pacmann_adaptive_diffusion/seed_4000/) |

Start with `diagnostics.png`, then connect its plots to `metrics.json`,
`config.yaml`, `training.json`, and `run.log`. Weights, point checkpoints,
predictions, and histories are also retained. These examples show how to inspect
a run; the method comparisons use all planned evaluation seeds.

![Reconstructed attenuation at saved Adam endpoints](figures/burgers_adaptive_diffusion/attenuation_seed_4000.png)

The colors show the fraction of base noise amplitude retained by the controller
at three saved Adam endpoints; black dots are the corresponding PDE points.
These maps are reconstructed from intermediate weights, not a replay of noise
draws. The final solution error in the table is evaluated after the complete
training schedule, including the last L-BFGS stage.

The optional demo uses the study architecture, point populations, and selected
sampler parameters with shorter training and smaller evaluation grids. It is an
engineering demonstration and is excluded from the scientific comparisons.
Its commands are in [README](../README.md#setup-and-execution).

## References

1. Maziar Raissi, Paris Perdikaris, and George Em Karniadakis (2019).
   [Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations](https://doi.org/10.1016/j.jcp.2018.10.045).
   *Journal of Computational Physics*, 378, 686–707.
2. Coen Visser, Alexander Heinlein, and Bianca Giovanardi (2026).
   [PACMANN: Point adaptive collocation method for artificial neural networks](https://doi.org/10.1016/j.cma.2025.118723).
   *Computer Methods in Applied Mechanics and Engineering*, 452, 118723.
3. Chenxi Wu, Min Zhu, Qinyang Tan, Yadhu Kartha, and Lu Lu (2023).
   [A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks](https://doi.org/10.1016/j.cma.2022.115671).
   *Computer Methods in Applied Mechanics and Engineering*, 403, 115671.
4. Lu Lu, Xuhui Meng, Zhiping Mao, and George Em Karniadakis (2021).
   [DeepXDE: A Deep Learning Library for Solving Differential Equations](https://doi.org/10.1137/19M1274067).
   *SIAM Review*, 63(1), 208–228.
5. Pietro Perona and Jitendra Malik (1990).
   [Scale-Space and Edge Detection Using Anisotropic Diffusion](https://doi.org/10.1109/34.56205).
   *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 12(7), 629–639.
6. J. M. Hammersley and D. C. Handscomb (1964).
   [*Monte Carlo Methods*](https://doi.org/10.1007/978-94-009-5819-7).
