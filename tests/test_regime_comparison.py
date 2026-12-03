"""Check final-error aggregation and same-seed method contrasts."""

import csv
import json

import numpy as np
import pytest
import yaml

from scripts.analysis import burgers_regime_comparison as comparison
from scripts.analysis.burgers_regime_comparison import (
    paired_statistics,
    prediction_errors,
)


def test_physical_time_and_complete_grid_errors():
    """Keep spatial error at each physical time distinct from complete-grid L2."""
    x, times = np.array([-1.0, 0.0, 1.0]), np.array([0.0, 0.99])
    xx, tt = np.meshgrid(x, times)
    reference = np.array([[1.0, 2.0, 2.0], [2.0, 0.0, 1.0]])
    error = np.array([[1.0, -1.0, 0.0], [0.0, 2.0, -1.0]])
    arrays = {
        "coordinates": np.column_stack((xx.ravel(), tt.ravel())),
        "reference": reference.reshape(-1, 1),
        "prediction": (reference + error).reshape(-1, 1),
    }
    actual_times, relative, rmse, overall = prediction_errors(arrays)
    np.testing.assert_array_equal(actual_times, times)
    np.testing.assert_allclose(relative, [np.sqrt(2 / 9), 1.0])
    np.testing.assert_allclose(rmse, np.sqrt([2 / 3, 5 / 3]))
    assert overall == pytest.approx(np.sqrt(7 / 14))
    assert overall != pytest.approx(np.mean(relative))

    arrays["coordinates"] = arrays["coordinates"][::-1]
    with pytest.raises(ValueError, match="time-major"):
        prediction_errors(arrays)


def test_pairing_retains_ties_and_large_errors():
    """Retain a worse mean even when other seeds improve or tie."""
    summary = paired_statistics([0.5, 4.0, 3.0], [1.0, 2.0, 3.0])
    assert summary["mean_difference"] == pytest.approx(0.5)
    assert summary["sample_sd_difference"] == pytest.approx(np.sqrt(1.75))
    assert (summary["improved"], summary["tied"], summary["worse"]) == (1, 1, 1)
    assert summary["median_ratio"] == 1.0


@pytest.mark.parametrize(
    "first,second", [([1, 2], [1]), ([0, 1], [1, 1]), ([np.nan, 1], [1, 1])]
)
def test_undefined_pairing_or_ratios_are_rejected(first, second):
    """Reject mismatched seeds and values that cannot support finite error ratios."""
    with pytest.raises(ValueError):
        paired_statistics(first, second)


@pytest.mark.parametrize("partial", [False, True])
def test_selected_figures_preserve_case_values_and_pairing(
    tmp_path, monkeypatch, partial
):
    """Keep omitted display cases from shifting data, sigma labels, or seed ratios."""
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    figures = {}

    def capture(figure, path, **kwargs):
        """Retain the plotted data for scientific checks without writing images."""
        figures[path.name] = figure

    monkeypatch.setattr(comparison.plt.Figure, "savefig", capture)
    errors, temporal = {}, {}
    times = np.array([0.0, 0.5, 0.99])
    for case in range(5):
        for index, method in enumerate(comparison.METHODS):
            if partial and method == comparison.ADAPTIVE and case not in (0, 3):
                continue
            values = 10 * case + (index + 1) ** 2 + np.linspace(0.1, 1, 10)
            for metric, _ in comparison.METRICS:
                errors[case, method, metric] = values
            temporal[case, method] = (times, np.repeat(values[:, None], 3, axis=1))
    selected = (0, 2, 3, 4)
    sigmas = [1e-5, 1e-4, 1e-3, 1e-4, 1e-6]

    comparison.plot_comparisons(
        errors, temporal, sigmas, selected, tmp_path / "figures"
    )

    final_axis = figures["final_errors.png"].axes[3]
    np.testing.assert_allclose(
        final_axis.collections[0].get_offsets()[:, 1],
        errors[4, "fixed_hammersley", "solution_l2_percent"],
    )
    ratio_axis = figures["diffusion_ratios.png"].axes[0]
    last_scatter = ratio_axis.collections[6].get_offsets()
    assert np.mean(last_scatter[:, 0]) == pytest.approx(3 - 0.12)
    np.testing.assert_allclose(
        last_scatter[:, 1],
        errors[4, "pacmann_diffusion", "solution_l2_percent"]
        / errors[4, "pacmann_adam", "solution_l2_percent"],
    )
    assert (
        "σ = 1e-06"
        in figures["diffusion_ratios.png"].axes[2].get_xticklabels()[-1].get_text()
    )
    temporal_axis = figures["solution_error_over_time.png"].axes[3]
    np.testing.assert_allclose(
        temporal_axis.lines[0].get_ydata(),
        temporal[4, "fixed_hammersley"][1].mean(axis=0),
    )
    adaptive_lines = [
        line
        for line in figures["baseline_ratios.png"].axes[0].lines
        if line.get_color() == comparison.COLORS[-1]
    ]
    assert len(adaptive_lines) == 1
    if partial:
        assert np.isnan(adaptive_lines[0].get_ydata()[[1, 3]]).all()
        assert np.isfinite(adaptive_lines[0].get_ydata()[[0, 2]]).all()
        assert any("Not" in text.get_text() for text in final_axis.texts)
        assert not any(
            line.get_color() == comparison.COLORS[-1] for line in temporal_axis.lines
        )
    right_axis = figures["diffusion_ratios.png"].axes[1]
    np.testing.assert_allclose(
        right_axis.collections[6].get_offsets()[:, 1],
        errors[4, "pacmann_adam", "solution_l2_percent"]
        / errors[4, "pacmann_diffusion", "solution_l2_percent"],
    )
    np.testing.assert_allclose(
        figures["diffusion_ratios.png"].axes[3].collections[6].get_offsets()[:, 1],
        errors[4, "pacmann_adam", "residual_rms"]
        / errors[4, "pacmann_diffusion", "residual_rms"],
    )
    assert [
        text.get_text() for text in figures["diffusion_ratios.png"].legends[0].texts
    ] == [label.replace("\n", " ") for label in comparison.LABELS[3:]]
    adaptive_ratio = right_axis.collections[10 if partial else 12].get_offsets()
    np.testing.assert_allclose(
        adaptive_ratio[:, 1],
        errors[3, comparison.ADAPTIVE, "solution_l2_percent"]
        / errors[3, "pacmann_diffusion", "solution_l2_percent"],
    )


@pytest.mark.parametrize("refined", [False, True])
def test_retained_sources_reused_endpoint_and_incomplete_batch(
    tmp_path, monkeypatch, refined
):
    """Read new retained runs, identify reused data, and never select incomplete seeds."""
    cases = [
        ("output/burgers/smooth", "0.1", 0.1, 4.2, 0.24),
        ("output/burgers/sharp", "0.01/π", 0.01 / np.pi, 151.9, 0.51),
    ]
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison, "CASES", cases)
    monkeypatch.setattr(comparison, "SEEDS", range(3))
    monkeypatch.setattr(comparison, "OUT", tmp_path / "derived")
    monkeypatch.setattr(comparison, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(comparison, "FOUR_REGIME_FIGURES", tmp_path / "four_regimes")
    monkeypatch.setattr(comparison, "FOCUSED_FIGURES", tmp_path / "focused")
    monkeypatch.setattr(comparison, "PRESENTATION_CASES", (0, 1))
    adaptive_campaign = "output/burgers/sharp_refined" if refined else cases[1][0]
    monkeypatch.setattr(
        comparison, "ADAPTIVE_CAMPAIGNS", {cases[1][0]: adaptive_campaign}
    )
    captured = []
    monkeypatch.setattr(
        comparison, "plot_comparisons", lambda *args: captured.append(args)
    )
    coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    for campaign, _, nu, _, _ in cases:
        common = {
            "campaign": campaign.split("/")[-1],
            "problem": {"viscosity": nu},
            "evaluation": {},
            "network": {},
            "training": {},
            "seeds": list(range(3)),
            "methods": {m: {} for m in comparison.METHODS[:-1]},
        }
        common["methods"]["pacmann_diffusion"] = {"sigma": 1e-4}
        frozen = dict(
            common,
            methods=dict(
                common["methods"], **{comparison.ADAPTIVE: {"sigma": 1e-4, "alpha": 1}}
            ),
        )
        config_path = tmp_path / "config" / f"{common['campaign']}.yaml"
        config_path.parent.mkdir(exist_ok=True)
        config_path.write_text(yaml.safe_dump(frozen))
        methods = comparison.METHODS[:-1] if nu == 0.1 else comparison.METHODS
        for method in methods:
            for seed in range(3):
                run = tmp_path / campaign / method / f"seed_{seed}"
                run.mkdir(parents=True)
                config = dict(
                    frozen if method == comparison.ADAPTIVE else common,
                    selected_method=method,
                    selected_seed=seed,
                )
                (run / "config.yaml").write_text(yaml.safe_dump(config))
                (run / "status.json").write_text(json.dumps({"status": "complete"}))
                (run / "metadata.json").write_text(
                    json.dumps(
                        {
                            "revision": "test-source",
                            "dataset_sha256": "test-reference",
                            "versions": {},
                        }
                    )
                )
                error = 0.01 * (seed + 1)
                (run / "metrics.json").write_text(
                    json.dumps(
                        {"final_relative_l2": error, "final_residual_rms": error}
                    )
                )
                np.savez(
                    run / "predictions.npz",
                    coordinates=coords,
                    reference=np.ones((4, 1)),
                    prediction=np.ones((4, 1)) + error,
                )
    if refined:
        # The revised batch has a distinct campaign, alpha, and one-method configuration.
        frozen["campaign"] = "sharp_refined"
        frozen["methods"] = {comparison.ADAPTIVE: {"sigma": 1e-4, "alpha": 0.5}}
        (tmp_path / "config/sharp_refined.yaml").write_text(yaml.safe_dump(frozen))
        for seed in range(3):
            run = tmp_path / adaptive_campaign / comparison.ADAPTIVE / f"seed_{seed}"
            run.mkdir(parents=True)
            previous = tmp_path / cases[1][0] / comparison.ADAPTIVE / f"seed_{seed}"
            for name in ("status.json", "metadata.json"):
                (run / name).write_bytes((previous / name).read_bytes())
            (run / "config.yaml").write_text(
                yaml.safe_dump(
                    dict(
                        frozen, selected_method=comparison.ADAPTIVE, selected_seed=seed
                    )
                )
            )
            error = 0.005 * (seed + 1)
            (run / "metrics.json").write_text(
                json.dumps({"final_relative_l2": error, "final_residual_rms": error})
            )
            np.savez(
                run / "predictions.npz",
                coordinates=coords,
                reference=np.ones((4, 1)),
                prediction=np.ones((4, 1)) + error,
            )
    comparison.main()
    with (comparison.OUT / "final_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 36
    assert len({row["source_run"] for row in rows}) == 33
    reused = [row for row in rows if row["reused_outcome"] == "True"]
    assert len(reused) == 3 and all(
        "pacmann_diffusion/" in row["source_run"] for row in reused
    )
    assert all(row["source_revision"] == "test-source" for row in rows)
    with (comparison.OUT / "paired_summary.csv").open() as f:
        paired_rows = list(csv.DictReader(f))
    assert (
        len(
            [
                row
                for row in paired_rows
                if row["method"] == comparison.ADAPTIVE and row["baseline"] == "rad"
            ]
        )
        == 4
    )
    revised_rows = [
        row
        for row in rows
        if row["method"] == comparison.ADAPTIVE and row["nu"] != "0.1"
    ]
    assert all(row["source_run"].startswith(adaptive_campaign) for row in revised_rows)
    errors = captured[0][0]
    np.testing.assert_allclose(
        errors[1, comparison.ADAPTIVE, "solution_l2_percent"],
        np.arange(1, 4) * (0.5 if refined else 1),
    )
    np.testing.assert_array_equal(
        errors[0, comparison.ADAPTIVE, "solution_l2_percent"],
        errors[0, "pacmann_diffusion", "solution_l2_percent"],
    )
    (
        tmp_path / adaptive_campaign / comparison.ADAPTIVE / "seed_2/predictions.npz"
    ).unlink()
    with pytest.raises(ValueError, match="Incomplete planned run"):
        comparison.main()
    assert len(captured) == 2


@pytest.mark.parametrize("stacked,count", [(False, 5), (True, 6)])
def test_focused_temporal_views_keep_method_selection_and_seed_aggregates(
    tmp_path, monkeypatch, stacked, count
):
    """Separate the five-method motivation from the six-method evaluation view."""
    temporal = {}
    times = np.array([0.0, 0.5, 0.99])
    methods = comparison.METHODS[:count]
    for index, method in enumerate(methods):
        values = np.arange(30, dtype=float).reshape(10, 3) + index + 1
        values[-1] *= 10
        temporal[3, method] = times, values
    figures = []
    monkeypatch.setattr(
        comparison.plt.Figure, "savefig", lambda figure, *a, **k: figures.append(figure)
    )
    comparison.plot_temporal_focus(
        temporal, 3, methods, tmp_path / "focused.png", stacked=stacked
    )
    mean_axis, median_axis = figures[0].axes
    for index, method in enumerate(methods):
        np.testing.assert_allclose(
            mean_axis.lines[index].get_ydata(), temporal[3, method][1].mean(axis=0)
        )
        np.testing.assert_allclose(
            median_axis.lines[index].get_ydata(),
            np.median(temporal[3, method][1], axis=0),
        )
    assert len(mean_axis.lines) == len(methods) + 1
    legend = " ".join(text.get_text() for text in figures[0].legends[0].get_texts())
    assert ("adaptive" in legend.lower()) == (count == 6)
