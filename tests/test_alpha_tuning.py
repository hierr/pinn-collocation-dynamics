"""Check finite-alpha screening, archival reuse, and ten-seed finalist selection."""

import hashlib
import json
import math

import pytest
import yaml

from scripts.run_experiments import run_burgers_alpha_tuning as tuning
from scripts.run_experiments import run_burgers_campaign as campaign


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """Use complete scientific settings with disposable references and destinations."""
    configs = tuning.load_configurations("0p0031830989")
    reference = tmp_path / "reference.npz"
    reference.write_bytes(b"reference bytes used only for provenance testing")
    for config in configs:
        # Start synthetic cases at screening; finalist tests promote their own winners.
        config["seeds"] = tuning.SCREEN_SEEDS.copy()
        config["problem"]["reference_path"] = str(reference)
    monkeypatch.setattr(tuning, "ROOT", tmp_path)
    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    monkeypatch.setattr(tuning, "load_configurations", lambda tag: configs)
    monkeypatch.setattr(tuning, "ACTION", "check")
    monkeypatch.setattr(tuning, "STAGE", "screen")
    return configs


def save_completed(configs, root, seeds=None, errors=None, roster=None):
    """Write known outcomes with the seed roster in force when each run executed."""
    paths = []
    for index, config in enumerate(configs):
        selected = config["seeds"] if seeds is None else seeds
        values = errors[index] if errors is not None else [0.1] * len(selected)
        nu_tag = f"{config['problem']['viscosity']:.8g}".replace(".", "p")
        fingerprint = hashlib.sha256(
            (root / config["problem"]["reference_path"]).read_bytes()
        ).hexdigest()
        for seed, error in zip(selected, values, strict=True):
            run = (
                root
                / "output/burgers"
                / f"nu_{nu_tag}"
                / config["campaign"]
                / tuning.METHOD
                / f"seed_{seed}"
            )
            run.mkdir(parents=True)
            saved = dict(config, selected_method=tuning.METHOD, selected_seed=seed)
            saved["seeds"] = config["seeds"] if roster is None else roster
            (run / "config.yaml").write_text(yaml.safe_dump(saved))
            (run / "status.json").write_text(json.dumps({"status": "complete"}))
            (run / "metadata.json").write_text(
                json.dumps(
                    {
                        "revision": f"source-{config['campaign']}",
                        "versions": {"torch": "test"},
                        "dataset_sha256": fingerprint,
                        "device": "cpu",
                    }
                )
            )
            (run / "metrics.json").write_text(
                json.dumps(
                    {
                        "final_relative_l2": error,
                        "final_residual_rms": error / 10,
                    }
                )
            )
            (run / "diagnostics.json").write_text("{}")
            (run / "diagnostics.png").write_bytes(b"test figure")
            paths.append(run)
    return paths


def originals(configs):
    """Return the four candidates with completed three-seed histories."""
    return [
        c
        for c in configs
        if c["methods"][tuning.METHOD]["alpha"] in tuning.ORIGINAL_ALPHAS
    ]


def test_exact_grids_budgets_and_reusable_initial_outcomes():
    """Preserve all scientific controls and account for 72 screening plus 24 finalist runs."""
    expected = {
        "0p0031830989": (0.1, 0.5, 1, 3, 10, 100),
        "0p01": (0.1, 1, 10, 20, 50, 100),
        "0p001": (0.1, 1, 5, 10, 20, 100),
    }
    assert tuning.ALPHA_GRIDS == expected
    assert tuning.ACTION == "check" and tuning.STAGE == "screen"
    assert tuning.NU_TAG == "0p0031830989"
    finalists = {
        "0p0031830989": (0.5, 10),
        "0p01": (20, 100),
        "0p001": (10, 20),
    }
    count = 0
    for nu_tag in expected:
        configs = tuning.load_configurations(nu_tag)
        tuning.check_tuning_configs(configs)
        baseline = yaml.safe_load(
            (
                tuning.ROOT
                / "output/burgers"
                / f"nu_{nu_tag}"
                / "alpha_1"
                / tuning.METHOD
                / "seed_3000/config.yaml"
            ).read_text()
        )
        for config in configs:
            alpha = config["methods"][tuning.METHOD]["alpha"]
            assert config["seeds"] == (
                tuning.FINALIST_SEEDS
                if alpha in finalists[nu_tag]
                else tuning.SCREEN_SEEDS
            )
            for field in ("problem", "network", "training", "evaluation"):
                assert config[field] == baseline[field]
            sampling = dict(config["methods"][tuning.METHOD])
            sampling.pop("alpha")
            frozen = dict(baseline["methods"][tuning.METHOD])
            frozen.pop("alpha")
            assert sampling == frozen
            count += (
                3
                if config["methods"][tuning.METHOD]["alpha"] in tuning.ORIGINAL_ALPHAS
                else 6
            )
        rows = tuning.read_results(originals(configs), tuning.ORIGINAL_SEEDS)
        assert all(len(row["errors"]) == 3 for row in rows)
    assert count == 72
    assert (
        len(expected) * 2 * (len(tuning.FINALIST_SEEDS) - len(tuning.SCREEN_SEEDS))
        == 24
    )


@pytest.mark.parametrize(
    "change",
    ["sigma", "alpha", "g_base", "training", "seeds", "method", "cadence", "campaign"],
)
def test_mismatched_scientific_controls_are_rejected(sweep, change):
    """Reject unintended changes beyond the approved alpha variation."""
    candidate = sweep[-1]
    sampling = candidate["methods"][tuning.METHOD]
    if change == "sigma":
        sampling["sigma"] *= 10
    elif change == "alpha":
        sampling["alpha"] = math.inf
    elif change == "g_base":
        sampling["g_base"] = 1.0
    elif change == "training":
        candidate["training"]["adam_steps"] += 1
    elif change == "seeds":
        candidate["seeds"] = [4000, 4001]
    elif change == "method":
        candidate["methods"]["pacmann_diffusion"] = {}
    elif change == "cadence":
        sampling["period"] *= 2
    else:
        candidate["campaign"] = sweep[0]["campaign"]
    with pytest.raises(ValueError):
        tuning.check_tuning_configs(sweep)


def test_three_six_and_ten_seed_archives_remain_unchanged(sweep, tmp_path):
    """Reuse each documented roster without rewriting the original run settings."""
    config = sweep[0]
    save_completed(
        [config], tmp_path, seeds=tuning.ORIGINAL_SEEDS, roster=tuning.ORIGINAL_SEEDS
    )
    save_completed([config], tmp_path, seeds=tuning.SCREEN_SEEDS[3:])
    config["seeds"] = tuning.FINALIST_SEEDS
    save_completed([config], tmp_path, seeds=tuning.FINALIST_SEEDS[6:])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rows = tuning.read_results([config], tuning.FINALIST_SEEDS)
    assert len(rows[0]["errors"]) == 10
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="configured roster"):
        tuning.read_results([config], [4000])


@pytest.mark.parametrize(
    "roster,selected_seed",
    [
        ([3000, 3001], 3000),
        ([3000, 3001, 4000], 3000),
        (list(range(3000, 3010)), 3000),
        ([3000, 3001, 3002], 3006),
    ],
)
def test_invalid_archived_rosters_or_seed_identity_are_rejected(
    sweep, tmp_path, roster, selected_seed
):
    """Reject undocumented rosters, roster contraction, and relabelled seeds."""
    run = save_completed(sweep[:1], tmp_path, seeds=[3000])[0]
    path = run / "config.yaml"
    saved = yaml.safe_load(path.read_text())
    saved.update(seeds=roster, selected_seed=selected_seed)
    path.write_text(yaml.safe_dump(saved))
    with pytest.raises(ValueError):
        tuning.read_results(sweep[:1], [3000])


def test_mean_ranking_retains_large_errors_and_ignores_residual_ranking(
    sweep, tmp_path
):
    """Keep a poor tail outcome even when it changes the winning alpha."""
    errors = [
        [0.001] * 5 + [100],
        [0.15] * 6,
        [0.1] * 6,
        [0.18] * 6,
        [0.2] * 6,
        [0.25] * 6,
    ]
    paths = save_completed(sweep, tmp_path, errors=errors)
    for run in paths[12:18]:
        metrics = json.loads((run / "metrics.json").read_text())
        metrics["final_residual_rms"] = 10.0
        (run / "metrics.json").write_text(json.dumps(metrics))
    rows = tuning.read_results(sweep, tuning.SCREEN_SEEDS)
    ranked = tuning.summarize_tuning(rows, tuning.SCREEN_SEEDS)
    assert [row["alpha"] for row in ranked[:2]] == [1, 0.5]
    assert rows[0]["errors"][3005] == 100


def test_exact_ties_favor_larger_alpha(sweep, tmp_path):
    """Preserve the existing weaker-attenuation tie-break between finite candidates."""
    save_completed(sweep, tmp_path)
    ranked = tuning.summarize_tuning(
        tuning.read_results(sweep, tuning.SCREEN_SEEDS), tuning.SCREEN_SEEDS
    )
    assert [row["alpha"] for row in ranked[:2]] == [100, 10]


@pytest.mark.parametrize("state", ["failed", "running", "missing_diagnostics"])
def test_incomplete_outcomes_block_selection(sweep, tmp_path, state):
    """Never rank candidates using only their completed favorable outcomes."""
    run = save_completed(sweep, tmp_path)[-1]
    if state == "missing_diagnostics":
        (run / "diagnostics.png").unlink()
    else:
        (run / "status.json").write_text(json.dumps({"status": state}))
    rows = tuning.read_results(sweep, tuning.SCREEN_SEEDS)
    assert 3005 in rows[-1]["failed" if state == "failed" else "pending"]
    assert tuning.summarize_tuning(rows, tuning.SCREEN_SEEDS) is None


@pytest.mark.parametrize(
    "changed", ["configuration", "dataset_sha256", "versions", "device", "metric"]
)
def test_saved_science_and_provenance_are_checked(sweep, tmp_path, changed):
    """Allow different source commits while rejecting scientifically incompatible results."""
    run = save_completed(sweep[:1], tmp_path)[-1]
    if changed == "configuration":
        path = run / "config.yaml"
        value = yaml.safe_load(path.read_text())
        value["training"]["learning_rate"] *= 2
    elif changed == "metric":
        path = run / "metrics.json"
        value = json.loads(path.read_text())
        value["final_relative_l2"] = math.inf
    else:
        path = run / "metadata.json"
        value = json.loads(path.read_text())
        value[changed] = (
            {"torch": "different"} if changed == "versions" else "different"
        )
    path.write_text(
        json.dumps(value) if path.suffix == ".json" else yaml.safe_dump(value)
    )
    with pytest.raises(ValueError):
        tuning.read_results(sweep[:1], tuning.SCREEN_SEEDS)


@pytest.mark.parametrize("action", ["check", "summarize"])
def test_read_only_actions_never_launch_or_write(sweep, tmp_path, monkeypatch, action):
    """Keep readiness checks and partial summaries independent from scientific execution."""
    save_completed(
        originals(sweep),
        tmp_path,
        seeds=tuning.ORIGINAL_SEEDS,
        roster=tuning.ORIGINAL_SEEDS,
    )
    monkeypatch.setattr(tuning, "ACTION", action)
    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **k: pytest.fail("Unexpected training")
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    tuning.main()
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_screen_preflights_all_new_destinations_before_launch(
    sweep, tmp_path, monkeypatch
):
    """A conflict in the last new seed must prevent every candidate from starting."""
    save_completed(
        originals(sweep),
        tmp_path,
        seeds=tuning.ORIGINAL_SEEDS,
        roster=tuning.ORIGINAL_SEEDS,
    )
    occupied = (
        tmp_path
        / "output/burgers/nu_0p0031830989/alpha_100"
        / tuning.METHOD
        / "seed_3005"
    )
    occupied.mkdir(parents=True)
    monkeypatch.setattr(tuning, "ACTION", "run")
    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **k: pytest.fail("Unexpected training")
    )
    with pytest.raises(FileExistsError):
        tuning.main()


def test_screen_runs_only_explicit_new_seed_blocks(
    sweep, tmp_path, monkeypatch, capsys
):
    """Reuse twelve original outcomes, launch 24 new runs, and preserve full YAML rosters."""
    calls = []
    monkeypatch.setattr(tuning, "ACTION", "run")

    def execute(config, method, seeds):
        """Complete a small known batch without launching processes or training."""
        assert method == tuning.METHOD and config["seeds"] == tuning.SCREEN_SEEDS
        calls.append((config["methods"][method]["alpha"], list(seeds)))
        save_completed([config], tmp_path, seeds=seeds)

    monkeypatch.setattr(campaign, "run_campaign", execute)
    with pytest.raises(ValueError, match="Original three-seed"):
        tuning.main()
    assert not calls
    save_completed(
        originals(sweep),
        tmp_path,
        seeds=tuning.ORIGINAL_SEEDS,
        roster=tuning.ORIGINAL_SEEDS,
    )
    tuning.main()
    assert calls == [
        (
            alpha,
            tuning.SCREEN_SEEDS[3:]
            if alpha in tuning.ORIGINAL_ALPHAS
            else tuning.SCREEN_SEEDS,
        )
        for alpha in tuning.ALPHA_GRIDS["0p0031830989"]
    ]
    assert sum(len(seeds) for _, seeds in calls) == 24
    assert "Screen finalists: [100, 10]" in capsys.readouterr().out


def test_finalists_require_complete_screen_and_promoted_yaml_rosters(
    sweep, tmp_path, monkeypatch
):
    """Block ten-seed extensions until screening finishes and both finalist YAMLs are explicit."""
    monkeypatch.setattr(tuning, "STAGE", "finalists")
    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **k: pytest.fail("Unexpected training")
    )
    with pytest.raises(ValueError, match="Complete the six-seed screen"):
        tuning.main()
    save_completed(sweep, tmp_path)
    with pytest.raises(ValueError, match="two finalist YAML"):
        tuning.main()


def test_finalists_extend_only_top_two_and_select_using_all_ten(
    sweep, tmp_path, monkeypatch, capsys
):
    """Allow the four extra outcomes to change the winner between the fixed finalists."""
    errors = [[0.5] * 6, [0.1] * 6, [0.3] * 6, [0.2] * 6, [0.6] * 6, [0.7] * 6]
    save_completed(sweep, tmp_path, errors=errors)
    for config in (sweep[1], sweep[3]):
        config["seeds"] = tuning.FINALIST_SEEDS
    monkeypatch.setattr(tuning, "STAGE", "finalists")
    monkeypatch.setattr(tuning, "ACTION", "run")
    calls = []

    def execute(config, method, seeds):
        """Save the planned four extra seeds with a known reversal of the initial ranking."""
        alpha = config["methods"][method]["alpha"]
        calls.append((alpha, list(seeds)))
        assert config["seeds"] == tuning.FINALIST_SEEDS
        save_completed(
            [config],
            tmp_path,
            seeds=seeds,
            errors=[[2.0 if alpha == 0.5 else 0.001] * 4],
        )

    monkeypatch.setattr(campaign, "run_campaign", execute)
    tuning.main()
    assert calls == [(0.5, [3006, 3007, 3008, 3009]), (3, [3006, 3007, 3008, 3009])]
    assert "Selected alpha: [3]" in capsys.readouterr().out


def test_promoted_finalists_are_read_only_in_check_and_summarize(
    sweep, tmp_path, monkeypatch
):
    """Read historical six-seed archives under ten-seed plans without changing files."""
    save_completed(sweep, tmp_path)
    for config in (sweep[-1], sweep[-2]):
        config["seeds"] = tuning.FINALIST_SEEDS
    monkeypatch.setattr(tuning, "STAGE", "finalists")
    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **k: pytest.fail("Unexpected training")
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for action in ("check", "summarize"):
        monkeypatch.setattr(tuning, "ACTION", action)
        tuning.main()
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_finalist_destination_conflict_prevents_both_launches(
    sweep, tmp_path, monkeypatch
):
    """Reject an occupied finalist seed before extending either candidate."""
    save_completed(sweep, tmp_path)
    for config in (sweep[-1], sweep[-2]):
        config["seeds"] = tuning.FINALIST_SEEDS
    occupied = (
        tmp_path
        / "output/burgers/nu_0p0031830989/alpha_100"
        / tuning.METHOD
        / "seed_3009"
    )
    occupied.mkdir(parents=True)
    monkeypatch.setattr(tuning, "ACTION", "run")
    monkeypatch.setattr(tuning, "STAGE", "finalists")
    monkeypatch.setattr(
        campaign, "run_campaign", lambda *a, **k: pytest.fail("Unexpected training")
    )
    with pytest.raises(FileExistsError):
        tuning.main()


@pytest.mark.parametrize("action,stage", [("invalid", "screen"), ("check", "invalid")])
def test_invalid_execution_selectors_do_not_start(sweep, monkeypatch, action, stage):
    """Reject unsupported actions and stages before loading or launching work."""
    monkeypatch.setattr(tuning, "ACTION", action)
    monkeypatch.setattr(tuning, "STAGE", stage)
    with pytest.raises(ValueError):
        tuning.main()


def test_screening_rejects_finalist_rosters_for_execution(sweep, tmp_path):
    """Do not accidentally run the screening stage with a promoted ten-seed plan."""
    sweep[0]["seeds"] = tuning.FINALIST_SEEDS
    with pytest.raises(ValueError, match="Screening YAMLs"):
        tuning.main()
