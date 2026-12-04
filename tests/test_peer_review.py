"""Check the review demo and completeness of the retained evidence."""

import hashlib
import json

import numpy as np
import pytest
import yaml

from scripts import run_peer_review as runner
from scripts.post_processing import analyze_burgers as analysis
from src import train


def test_review_demo_trains_evaluates_and_rejects_overwrite(
    all_methods_config, tmp_path, monkeypatch
):
    """Exercise the demo with a tiny budget and preserve a completed destination."""
    config = all_methods_config
    config["network"]["layers"] = [2, 8, 1]
    config["methods"]["pacmann_adaptive_diffusion"] = dict(
        config["methods"]["pacmann_diffusion"], alpha=0.5, g_base=np.pi
    )
    config["training"].update(phases=1, adam_steps=2, display_every=1)
    config["training"]["lbfgs"].update(maxiter=2, maxfun=3)
    config_path = tmp_path / "demo.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(runner, "CONFIG_PATH", config_path)
    monkeypatch.setattr(runner, "METHOD", "pacmann_adaptive_diffusion")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    monkeypatch.setattr(
        "src.artifacts.subprocess.check_output", lambda *args, **kwargs: "test-revision"
    )

    runner.main()
    run = next(tmp_path.glob("output/burgers/*/pacmann_adaptive_diffusion/seed_*"))
    metrics = json.loads((run / "metrics.json").read_text())
    assert np.isfinite(list(metrics.values())).all()
    assert metrics["movement_events"] == 1
    assert (run / "diagnostics.png").is_file()
    assert yaml.safe_load((run / "config.yaml").read_text())["selected_seed"] == 1000

    before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    with pytest.raises(FileExistsError):
        runner.main()
    assert all(path.read_bytes() == content for path, content in before.items())


def test_compact_evidence_retains_every_evaluation_seed():
    """Keep all executed method/seeds and distinguish the two unrun adaptive cases."""
    protocols = sorted(train.ROOT.glob("config/*_10seed.yaml"))
    assert len(protocols) == 6
    unrun_adaptive = {"burgers_nu_0p1_10seed", "burgers_nu_0p031415927_10seed"}
    count = 0
    for path in protocols:
        config = yaml.safe_load(path.read_text())
        campaign = train.ROOT / "output/burgers" / config["campaign"]
        fingerprint = hashlib.sha256(
            (train.ROOT / config["problem"]["reference_path"]).read_bytes()
        ).hexdigest()
        assert config["seeds"] == list(range(4000, 4010))
        if config["campaign"] in unrun_adaptive:
            assert not (campaign / "pacmann_adaptive_diffusion").is_dir()
        for method in config["methods"]:
            if (
                method == "pacmann_adaptive_diffusion"
                and config["campaign"] in unrun_adaptive
            ):
                continue
            for seed in config["seeds"]:
                run = campaign / method / f"seed_{seed}"
                archived = yaml.safe_load((run / "config.yaml").read_text())
                assert archived["selected_seed"] == seed
                assert archived["selected_method"] == method
                for field in (
                    "problem",
                    "network",
                    "training",
                    "evaluation",
                ):
                    assert archived[field] == config[field]
                assert archived["methods"][method] == config["methods"][method]
                metadata = json.loads((run / "metadata.json").read_text())
                assert metadata["dataset_sha256"] == fingerprint
                assert (
                    json.loads((run / "status.json").read_text())["status"]
                    == "complete"
                )
                metrics = json.loads((run / "metrics.json").read_text())
                assert np.isfinite(list(metrics.values())).all()
                count += 1
    assert count == 290


def test_adaptive_demo_preserves_frozen_scientific_settings():
    """Keep the optional demo's method, reference, architecture, and point budgets matched."""
    config = yaml.safe_load(runner.CONFIG_PATH.read_text())
    frozen = yaml.safe_load(
        (
            train.ROOT / "config/burgers_nu_0p0031830989_alpha_0p5_10seed.yaml"
        ).read_text()
    )
    assert runner.METHOD == "pacmann_adaptive_diffusion"
    assert config["problem"] == frozen["problem"]
    assert config["network"] == frozen["network"]
    assert config["methods"][runner.METHOD] == frozen["methods"][runner.METHOD]
    assert config["seeds"] == [0]
    assert config["training"]["adam_steps"] == 500
