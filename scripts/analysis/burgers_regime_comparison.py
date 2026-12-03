"""Reproduce the accepted final-error and physical-time comparisons for Burgers."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/burgers/regime_comparison"
FIGURES = ROOT / "docs/figures/burgers_regime_comparison"
FOUR_REGIME_FIGURES = FIGURES / "four_regimes"
FOCUSED_FIGURES = ROOT / "docs/figures/burgers_adaptive_diffusion"
SEEDS = range(4000, 4010)
# Peak gradients and times use the same native-grid reference characterization.
CASES = [
    ("output/burgers/burgers_nu_0p1_10seed", "0.1", 0.1, 4.211433, 0.240),
    (
        "output/burgers/burgers_nu_0p031415927_10seed",
        "π/100",
        np.pi / 100,
        11.872671,
        0.515,
    ),
    ("output/burgers/burgers_nu_0p01_10seed", "0.01", 0.01, 44.565582, 0.540),
    (
        "output/burgers/burgers_nu_0p0031830989_10seed",
        "0.01/π",
        0.01 / np.pi,
        151.932819,
        0.510,
    ),
    (
        "output/burgers/burgers_nu_0p001_10seed",
        "0.001",
        0.001,
        494.985806,
        0.505,
    ),
]
# Keep pi/100 in the complete analysis; its inclusion in the main slides is deferred.
PRESENTATION_CASES = (0, 2, 3, 4)
# Use the refined alpha 0.5 batch while retaining the earlier alpha 1 campaign.
ADAPTIVE_CAMPAIGNS = {
    "output/burgers/burgers_nu_0p0031830989_10seed": (
        "output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed"
    ),
}
METHODS = [
    "fixed_hammersley",
    "random_resampling",
    "rad",
    "pacmann_adam",
    "pacmann_diffusion",
    "pacmann_adaptive_diffusion",
]
ADAPTIVE = "pacmann_adaptive_diffusion"
LABELS = [
    "Hammersley",
    "Random",
    "RAD",
    "PACMANN",
    "PACMANN\n+ diffusion",
    "PACMANN\n+ adaptive diffusion",
]
# Separate method colors from the reference figures' time and viscosity palettes.
COLORS = ["#363b41", "#8a8f94", "#008b8b", "#b18b00", "#b5166b", "#4263c7"]
ENDPOINT_NOTE = (
    "* Adaptive diffusion at ν = 0.1 reuses the constant-diffusion outcomes."
)
METRICS = [
    ("solution_l2_percent", "Solution relative L2 (%)"),
    ("residual_rms", "PDE residual RMS"),
]


def prediction_errors(arrays):
    """Return times, per-time relative L2 and RMSE, and complete-grid relative L2."""
    coordinates, reference, prediction = (
        arrays[key] for key in ("coordinates", "reference", "prediction")
    )
    x, times = np.unique(coordinates[:, 0]), np.unique(coordinates[:, 1])
    xx, tt = np.meshgrid(x, times)
    if not np.array_equal(coordinates, np.column_stack((xx.ravel(), tt.ravel()))):
        raise ValueError("Predictions must use a complete, time-major Cartesian grid")
    if reference.shape != (xx.size, 1) or prediction.shape != reference.shape:
        raise ValueError(
            "Prediction and reference shapes must match the evaluation grid"
        )
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("Predictions and references must be finite")
    reference = reference.reshape(xx.shape)
    error = prediction.reshape(xx.shape) - reference
    norms = np.linalg.norm(reference, axis=1)
    if np.any(norms == 0):
        raise ValueError("Per-time relative L2 requires nonzero reference norms")
    return (
        times,
        np.linalg.norm(error, axis=1) / norms,
        np.sqrt(np.mean(error**2, axis=1)),
        np.linalg.norm(error) / np.linalg.norm(reference),
    )


def paired_statistics(first, second):
    """Summarize same-seed error differences and ratios without discarding outcomes."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.ndim != 1 or first.size < 2:
        raise ValueError("Paired comparisons require matching seed vectors")
    if not all(
        np.isfinite(values).all() and np.all(values > 0) for values in (first, second)
    ):
        raise ValueError("Error ratios require finite, strictly positive errors")
    difference = first - second
    return {
        "mean_difference": float(np.mean(difference)),
        "sample_sd_difference": float(np.std(difference, ddof=1)),
        "improved": int(np.sum(difference < 0)),
        "tied": int(np.sum(difference == 0)),
        "worse": int(np.sum(difference > 0)),
        "median_ratio": float(np.median(first / second)),
    }


def write_csv(name, rows):
    """Save one derived table with explicit column names."""
    with (OUT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Compare retained original runs, completed adaptive batches, and the reused endpoint."""
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    errors, temporal, sigmas = {}, {}, []
    final_rows, temporal_rows, summary_rows = [], [], []

    # Recompute solution errors from final predictions; retain archived residual scores.
    for case_index, (campaign, _, nu, gradient, _) in enumerate(CASES):
        first_run = ROOT / campaign / METHODS[0] / f"seed_{SEEDS[0]}"
        common = yaml.safe_load((first_run / "config.yaml").read_text())
        common_metadata = json.loads((first_run / "metadata.json").read_text())
        sigmas.append(common["methods"]["pacmann_diffusion"]["sigma"])
        shared_grid = None
        for method in METHODS:
            # The smooth-regime selection is the existing constant endpoint, not new data.
            source_method = (
                "pacmann_diffusion" if method == ADAPTIVE and nu == 0.1 else method
            )
            source_campaign = (
                ADAPTIVE_CAMPAIGNS.get(campaign, campaign)
                if method == ADAPTIVE
                else campaign
            )
            reused = source_method != method
            if (
                method == ADAPTIVE
                and not (ROOT / source_campaign / source_method).is_dir()
            ):
                continue
            expected_methods = common["methods"]
            if source_method == ADAPTIVE:
                frozen = yaml.safe_load(
                    (ROOT / "config" / f"{Path(source_campaign).name}.yaml").read_text()
                )
                expected_methods = frozen["methods"]
            solution_errors, residual_errors, profiles = [], [], []
            for seed in SEEDS:
                run = ROOT / source_campaign / source_method / f"seed_{seed}"
                required = (
                    "config.yaml",
                    "metadata.json",
                    "status.json",
                    "metrics.json",
                    "predictions.npz",
                )
                if not all((run / name).is_file() for name in required):
                    raise ValueError(f"Incomplete planned run: {run}")
                config = yaml.safe_load((run / "config.yaml").read_text())
                if (
                    any(
                        config[key] != common[key]
                        for key in (
                            "problem",
                            "evaluation",
                            "network",
                            "training",
                        )
                    )
                    or config["campaign"] != Path(source_campaign).name
                    or not np.isclose(
                        config["problem"]["viscosity"], nu, rtol=1e-12, atol=0
                    )
                    or config["methods"] != expected_methods
                    or config["seeds"] != list(SEEDS)
                    or config["selected_method"] != source_method
                    or config["selected_seed"] != seed
                ):
                    raise ValueError(f"Scientific configuration mismatch: {run}")
                if (
                    json.loads((run / "status.json").read_text())["status"]
                    != "complete"
                ):
                    raise ValueError(f"Incomplete planned run: {run}")
                metadata = json.loads((run / "metadata.json").read_text())
                if any(
                    metadata[key] != common_metadata[key]
                    for key in ("dataset_sha256", "versions")
                ):
                    raise ValueError(f"Reference or dependency mismatch: {run}")
                metrics = json.loads((run / "metrics.json").read_text())
                with np.load(run / "predictions.npz", allow_pickle=False) as arrays:
                    times, relative, rmse, overall = prediction_errors(arrays)
                    if shared_grid is None:
                        shared_grid = (
                            arrays["coordinates"].copy(),
                            arrays["reference"].copy(),
                        )
                    elif not (
                        np.array_equal(shared_grid[0], arrays["coordinates"])
                        and np.array_equal(shared_grid[1], arrays["reference"])
                    ):
                        raise ValueError(f"Evaluation grid or reference differs: {run}")
                if not np.isclose(
                    overall, metrics["final_relative_l2"], rtol=1e-10, atol=1e-12
                ):
                    raise ValueError(
                        f"Archived solution score differs from predictions: {run}"
                    )
                solution_errors.append(100 * overall)
                residual_errors.append(metrics["final_residual_rms"])
                profiles.append(100 * relative)
                final_rows.append(
                    {
                        "nu": nu,
                        "peak_reference_gradient": gradient,
                        "selected_diffusion_sigma": sigmas[-1],
                        "method": method,
                        "seed": seed,
                        "source_run": str(run.relative_to(ROOT)),
                        "source_revision": metadata["revision"],
                        "reused_outcome": reused,
                        "solution_l2_percent": 100 * overall,
                        "residual_rms": metrics["final_residual_rms"],
                    }
                )
                temporal_rows.extend(
                    {
                        "nu": nu,
                        "method": method,
                        "seed": seed,
                        "source_run": str(run.relative_to(ROOT)),
                        "reused_outcome": reused,
                        "time": time,
                        "solution_l2_percent": value,
                        "solution_rmse": absolute,
                    }
                    for time, value, absolute in zip(times, 100 * relative, rmse)
                )
            temporal[case_index, method] = (times, np.array(profiles))
            for (metric, _), values in zip(METRICS, (solution_errors, residual_errors)):
                values = np.array(values)
                if not np.isfinite(values).all() or np.any(values <= 0):
                    raise ValueError(
                        f"Ratios and log plots require positive finite {metric}"
                    )
                errors[case_index, method, metric] = values
                summary_rows.append(
                    {
                        "nu": nu,
                        "method": method,
                        "reused_outcome": reused,
                        "metric": metric,
                        "mean": np.mean(values),
                        "sample_sd": np.std(values, ddof=1),
                        "median": np.median(values),
                        "minimum": np.min(values),
                        "maximum": np.max(values),
                    }
                )
        print(
            f"Verified final solution scores at ν={nu:.10g}; adaptive: "
            f"{'reused endpoint' if nu == 0.1 else 'complete' if (case_index, ADAPTIVE) in temporal else 'not run'}",
            flush=True,
        )

    # Preserve seed pairing within each viscosity; do not pool different regimes.
    contrasts = [
        (method, baseline) for baseline in METHODS[:2] for method in METHODS[2:]
    ]
    contrasts += [(METHODS[1], METHODS[0]), (METHODS[4], METHODS[3])]
    contrasts += [(ADAPTIVE, baseline) for baseline in METHODS[2:5]]
    paired_rows, ratio_rows = [], []
    for case_index, (_, _, nu, gradient, _) in enumerate(CASES):
        for method, baseline in contrasts:
            for metric, _ in METRICS:
                if (case_index, method, metric) not in errors:
                    continue
                first, second = (
                    errors[case_index, method, metric],
                    errors[case_index, baseline, metric],
                )
                paired_rows.append(
                    dict(
                        nu=nu,
                        method=method,
                        baseline=baseline,
                        metric=metric,
                        **paired_statistics(first, second),
                    )
                )
                ratio_rows.extend(
                    {
                        "nu": nu,
                        "peak_reference_gradient": gradient,
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "seed": seed,
                        "ratio": ratio,
                    }
                    for seed, ratio in zip(SEEDS, first / second)
                )
    write_csv("final_metrics.csv", final_rows)
    write_csv("final_summary.csv", summary_rows)
    write_csv("paired_summary.csv", paired_rows)
    write_csv("paired_seed_ratios.csv", ratio_rows)
    write_csv("physical_time_errors.csv", temporal_rows)

    plot_comparisons(errors, temporal, sigmas, range(len(CASES)), FIGURES)
    plot_comparisons(errors, temporal, sigmas, PRESENTATION_CASES, FOUR_REGIME_FIGURES)
    sharp_case = next(index for index, case in enumerate(CASES) if case[1] == "0.01/π")
    plot_temporal_focus(
        temporal,
        sharp_case,
        METHODS[:5],
        FOCUSED_FIGURES / "motivation_nu_0p0031830989.png",
    )
    plot_temporal_focus(
        temporal,
        sharp_case,
        METHODS,
        FOCUSED_FIGURES / "refined_nu_0p0031830989.png",
        stacked=True,
    )
    print(f"Saved five CSV tables in {OUT.relative_to(ROOT)}")


def plot_comparisons(errors, temporal, sigmas, case_indices, destination):
    """Save the four comparison figures for an explicit selection of viscosity cases."""
    destination.mkdir(parents=True, exist_ok=True)
    # Match figure widths and header spacing so titles keep the same displayed size.
    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.titlesize": 12,
            "figure.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    jitter = np.linspace(-0.14, 0.14, len(SEEDS))
    method_handles = [
        Line2D(
            [],
            [],
            color=color,
            linestyle="--" if method == ADAPTIVE else "-",
            label=label.replace("\n", " "),
        )
        for method, color, label in zip(METHODS, COLORS, LABELS)
    ]
    selected_cases = [CASES[index] for index in case_indices]
    case_labels = [
        f"ν = {label}\nG = {gradient:.2f}"
        for _, label, _, gradient, _ in selected_cases
    ]

    # Show every final outcome, including tails, with full-seed mean and median.
    fig, axes = plt.subplots(
        2, len(case_indices), figsize=(14, 8), sharey="row", squeeze=False
    )
    for row, (metric, ylabel) in enumerate(METRICS):
        for column, case_index in enumerate(case_indices):
            ax = axes[row, column]
            for index, (method, color) in enumerate(zip(METHODS, COLORS)):
                if (case_index, method, metric) not in errors:
                    ax.text(
                        index,
                        0.04,
                        "Not\nrun",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=7,
                        color="0.45",
                    )
                    continue
                values = errors[case_index, method, metric]
                ax.scatter(index + jitter, values, color=color, s=19, alpha=0.85)
                ax.scatter(
                    index, np.mean(values), color="black", marker="D", s=28, zorder=4
                )
                ax.hlines(
                    np.median(values),
                    index - 0.23,
                    index + 0.23,
                    color="black",
                    linewidth=1.8,
                )
            tick_labels = LABELS[:4] + ["Constant diff.", "Adaptive diff."]
            if CASES[case_index][2] == 0.1:
                tick_labels[-1] = "Adaptive diff.*"
            ax.set(
                yscale="log",
                xticks=range(len(METHODS)),
                xticklabels=tick_labels,
                xlim=(-0.55, len(METHODS) - 0.45),
            )
            ax.tick_params(axis="x", labelsize=9, labelrotation=35)
            plt.setp(ax.get_xticklabels(), ha="right")
            ax.grid(axis="y", alpha=0.2)
            if row == 0:
                ax.set_title(case_labels[column])
            if column == 0:
                ax.set_ylabel(ylabel)
    fig.suptitle(
        "Final-model accuracy",
        y=1 - 0.12 / fig.get_figheight(),
    )
    fig.text(
        0.5,
        1 - 0.34 / fig.get_figheight(),
        "All ten seeds for each completed method",
        ha="center",
        va="top",
        fontsize=9,
        weight="normal",
        color="0.35",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color="black",
                marker="D",
                linestyle="none",
                label="Arithmetic mean (all seeds)",
            ),
            Line2D([], [], color="black", linewidth=1.8, label="Median (all seeds)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=2,
        frameon=False,
    )
    fig.text(0.5, 0.014, ENDPOINT_NOTE, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.12, 1, 0.94))
    fig.savefig(destination / "final_errors.png", dpi=200)
    plt.close(fig)

    # Compare relative benefits to both sampling baselines using the same seeds.
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey="row")
    for row, (metric, _) in enumerate(METRICS):
        for column, baseline in enumerate(METHODS[:2]):
            ax = axes[row, column]
            for index, method in enumerate(METHODS[1:], start=1):
                if method == baseline:
                    continue
                medians = np.full(len(case_indices), np.nan)
                for position_index, case_index in enumerate(case_indices):
                    if (case_index, method, metric) not in errors:
                        continue
                    ratio = (
                        errors[case_index, method, metric]
                        / errors[case_index, baseline, metric]
                    )
                    position = position_index + (index - len(METHODS) / 2) * 0.13
                    ax.scatter(
                        position + jitter * 0.18,
                        ratio,
                        color=COLORS[index],
                        s=16,
                        alpha=0.65,
                    )
                    medians[position_index] = np.median(ratio)
                ax.plot(
                    np.arange(len(case_indices)) + (index - len(METHODS) / 2) * 0.13,
                    medians,
                    color=COLORS[index],
                    marker="o",
                    linewidth=1.5,
                    linestyle="--" if method == ADAPTIVE else "-",
                )
            ax.axhline(1, color="black", linestyle="--", linewidth=1)
            ax.set(
                yscale="log", xticks=range(len(case_indices)), xticklabels=case_labels
            )
            ax.grid(axis="y", alpha=0.2)
            if row == 0:
                ax.set_title(f"Relative to {LABELS[column]}")
            if column == 0:
                ax.set_ylabel(
                    "Solution-error ratio" if row == 0 else "Residual-RMS ratio"
                )
    fig.suptitle(
        "Paired final-error ratios across reference regimes",
        y=1 - 0.12 / fig.get_figheight(),
    )
    fig.text(
        0.5,
        1 - 0.34 / fig.get_figheight(),
        "Below 1 favors the method; lines connect paired-ratio medians.",
        ha="center",
        va="top",
        fontsize=9,
        weight="normal",
        color="0.35",
    )
    fig.legend(
        handles=method_handles[1:],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        frameon=False,
    )
    fig.text(0.5, 0.014, ENDPOINT_NOTE, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.14, 1, 0.92))
    fig.savefig(destination / "baseline_ratios.png", dpi=200)
    plt.close(fig)

    # Isolate diffusion's incremental effect under the frozen per-viscosity tuning policy.
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True, sharey="row")
    for row, (metric, _) in enumerate(METRICS):
        for column, baseline in enumerate(METHODS[3:5]):
            ax = axes[row, column]
            variants = [4, 5] if column == 0 else [3, 5]
            for variant_index, index in enumerate(variants):
                method = METHODS[index]
                offset = (variant_index - (len(variants) - 1) / 2) * 0.24
                for position_index, case_index in enumerate(case_indices):
                    if (case_index, method, metric) not in errors:
                        if column == 1:
                            ax.text(
                                position_index,
                                0.04,
                                "Adaptive:\nnot run",
                                transform=ax.get_xaxis_transform(),
                                ha="center",
                                fontsize=8,
                                color="0.45",
                            )
                        continue
                    ratio = (
                        errors[case_index, method, metric]
                        / errors[case_index, baseline, metric]
                    )
                    position = position_index + offset
                    ax.scatter(
                        position + jitter * 0.5, ratio, color=COLORS[index], s=22
                    )
                    ax.hlines(
                        np.median(ratio),
                        position - 0.09,
                        position + 0.09,
                        color="black",
                        linewidth=1.8,
                    )
            ax.axhline(1, color="black", linestyle="--", linewidth=1)
            ax.set(
                yscale="log",
                xticks=range(len(case_indices)),
                xticklabels=[
                    f"ν = {CASES[index][1]}\nσ = {sigmas[index]:g}"
                    for index in case_indices
                ],
            )
            if row == 0:
                ax.set_title(
                    "Relative to PACMANN"
                    if column == 0
                    else "Relative to constant diffusion"
                )
            if column == 0:
                ax.set_ylabel(
                    "Solution-error ratio" if row == 0 else "Residual-RMS ratio"
                )
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Paired diffusion effect", y=1 - 0.12 / fig.get_figheight())
    fig.text(
        0.5,
        1 - 0.34 / fig.get_figheight(),
        "Below 1 favors the method; black bars show paired-ratio medians.",
        ha="center",
        va="top",
        fontsize=9,
        weight="normal",
        color="0.35",
    )
    fig.legend(
        handles=method_handles[3:],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        frameon=False,
    )
    fig.text(0.5, 0.014, ENDPOINT_NOTE, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    fig.savefig(destination / "diffusion_ratios.png", dpi=200)
    plt.close(fig)

    # Physical time refers to the solution coordinate, not optimizer or elapsed time.
    fig, axes = plt.subplots(
        2,
        len(case_indices),
        figsize=(14, 7.8),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    for column, case_index in enumerate(case_indices):
        case = CASES[case_index]
        for method, color in zip(METHODS, COLORS):
            if (case_index, method) not in temporal:
                continue
            times, profiles = temporal[case_index, method]
            style = "--" if method == ADAPTIVE else "-"
            axes[0, column].plot(
                times, np.mean(profiles, axis=0), color=color, linestyle=style
            )
            axes[1, column].plot(
                times, np.median(profiles, axis=0), color=color, linestyle=style
            )
        for row in range(2):
            axes[row, column].axvline(
                case[4], color="black", linestyle=":", linewidth=1
            )
            axes[row, column].set(yscale="log", xlim=(0, 0.99))
            axes[row, column].grid(alpha=0.2)
        axes[0, column].set_title(case_labels[column])
        if (case_index, ADAPTIVE) not in temporal:
            axes[0, column].text(
                0.03,
                0.94,
                "Adaptive: not run",
                transform=axes[0, column].transAxes,
                ha="left",
                fontsize=8,
                color="0.45",
            )
        axes[1, column].set_xlabel("Physical time t")
    axes[0, 0].set_ylabel("Mean solution relative L2 (%)")
    axes[1, 0].set_ylabel("Median solution relative L2 (%)")
    fig.suptitle(
        "Final-model solution error over physical time",
        y=1 - 0.12 / fig.get_figheight(),
    )
    fig.legend(
        handles=method_handles
        + [
            Line2D(
                [],
                [],
                color="black",
                linestyle=":",
                label="Peak reference gradient time",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.03),
        ncol=3,
        frameon=False,
    )
    fig.text(0.5, 0.014, ENDPOINT_NOTE, ha="center", fontsize=8, color="0.35")
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(destination / "solution_error_over_time.png", dpi=200)
    plt.close(fig)
    print(f"Saved four figures in {destination.relative_to(ROOT)}")


def plot_temporal_focus(temporal, case_index, methods, output, *, stacked=False):
    """Plot one regime's mean and median errors for an explicit set of methods."""
    output.parent.mkdir(parents=True, exist_ok=True)
    case = CASES[case_index]
    fig, axes = plt.subplots(
        2 if stacked else 1,
        1 if stacked else 2,
        figsize=(6.5, 6.8) if stacked else (11.5, 4.7),
        sharex=True,
        squeeze=False,
    )
    axes = axes.ravel()
    handles = []
    compact_labels = [
        "Hammersley",
        "Random",
        "RAD",
        "PACMANN",
        "Const. diff.",
        "Adaptive diff.",
    ]

    # Keep every seed, using the same profiles and method colors as the full comparison.
    for method in methods:
        index = METHODS.index(method)
        times, profiles = temporal[case_index, method]
        style = "--" if method == ADAPTIVE else "-"
        label = compact_labels[index] if stacked else LABELS[index].replace("\n", " ")
        for ax, values in zip(
            axes, (np.mean(profiles, axis=0), np.median(profiles, axis=0))
        ):
            (line,) = ax.plot(
                times,
                values,
                color=COLORS[index],
                linestyle=style,
                linewidth=2,
                label=label,
            )
        handles.append(line)
    for ax, title in zip(axes, ("Mean over ten seeds", "Median over ten seeds")):
        peak = ax.axvline(case[4], color="black", linestyle=":", linewidth=1.2)
        ax.set(yscale="log", xlim=(0, 0.99))
        ax.set_title(title, fontsize=17, weight="semibold")
        if not stacked:
            ax.set_ylabel("Solution relative L2 (%)", fontsize=15)
        ax.tick_params(labelsize=14)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if not stacked or ax is axes[-1]:
            ax.set_xlabel("Physical time t", fontsize=15)
    handles.append(peak)
    if stacked:
        fig.supylabel("Solution relative L2 (%)", x=0.025, y=0.59, fontsize=15)
    fig.suptitle(
        f"Final-model error at ν = {case[1]}", fontsize=18, weight="semibold", y=0.99
    )
    fig.legend(
        handles=handles,
        labels=[line.get_label() for line in handles[:-1]] + ["Peak gradient time"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2 if stacked else 3,
        fontsize=14 if stacked else 13,
        frameon=False,
        columnspacing=1.0,
        handlelength=2,
    )
    fig.tight_layout(rect=(0, 0.22 if stacked else 0.19, 1, 0.94))
    fig.savefig(output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
