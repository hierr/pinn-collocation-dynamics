"""Check the selected controller illustration against known archived gradients."""

import hashlib
import json

import numpy as np
import pytest
import torch
import yaml
from deepxde import config as dde_config

from scripts.illustrations import plot_burgers_adaptive_attenuation as illustration
from src.burgers import build_model, load_reference


def test_illustration_uses_the_selected_gradient_and_matching_adam_points(
    config, tmp_path, monkeypatch
):
    """Restore three known linear models without changing their saved weights or points."""
    monkeypatch.setattr(illustration, "ROOT", tmp_path)
    monkeypatch.setattr(illustration, "CAMPAIGN", tmp_path / "campaign")
    monkeypatch.setattr(illustration, "OUTPUT", tmp_path / "figure.png")
    config["network"]["layers"] = [2, 1]
    config["methods"][illustration.METHOD] = {
        "sigma": 1e-4,
        "alpha": 0.5,
        "g_base": np.pi,
    }
    run = illustration.CAMPAIGN / illustration.METHOD / f"seed_{illustration.SEED}"
    (run / "models").mkdir(parents=True)
    (run / "points").mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    coordinates, reference, fingerprint = load_reference(
        tmp_path, config["problem"], 17
    )
    (run / "metadata.json").write_text(json.dumps({"dataset_sha256": fingerprint}))
    np.savez(
        run / "predictions.npz",
        coordinates=coordinates,
        reference=reference,
        prediction=np.zeros_like(reference),
    )
    dde_config.set_default_float("float64")
    model, _ = build_model(config["problem"], config["network"])
    for phase in illustration.PHASES:
        with torch.no_grad():
            model.net.linears[0].weight.copy_(torch.tensor([[float(phase), 7.0]]))
            model.net.linears[0].bias.zero_()
        torch.save(model.net.state_dict(), run / f"models/phase_{phase:02d}_adam.pt")
        np.savez(
            run / f"points/phase_{phase:02d}_adam.npz",
            interior=np.array([[0.01 * phase, 0.5]]),
        )
    before = {path: path.read_bytes() for path in run.rglob("*") if path.is_file()}
    figures = []
    monkeypatch.setattr(
        illustration.plt.Figure,
        "savefig",
        lambda figure, *a, **k: figures.append(figure),
    )
    illustration.main()
    for phase, axis in zip(illustration.PHASES, figures[0].axes[:3]):
        np.testing.assert_allclose(
            axis.collections[0].get_array(), 1 / np.hypot(1, phase / (0.5 * np.pi))
        )
        np.testing.assert_allclose(
            axis.collections[1].get_offsets(), [[0.01 * phase, 0.5]]
        )
    assert all(path.read_bytes() == contents for path, contents in before.items())

    # A different reference must be rejected before producing a scientific illustration.
    (run / "metadata.json").write_text(
        json.dumps({"dataset_sha256": hashlib.sha256(b"other").hexdigest()})
    )
    with pytest.raises(ValueError, match="Reference differs"):
        illustration.main()
