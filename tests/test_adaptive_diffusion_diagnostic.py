"""Check spatial derivatives and archived-state alignment in the attenuation map."""

import hashlib
import json

import numpy as np
import pytest
import torch
import yaml
from deepxde import config as dde_config

from scripts.analysis import diagnose_burgers_adaptive_diffusion as diagnostic
from src.burgers import build_model, load_reference


def test_solution_operator_selects_the_spatial_derivative():
    """Keep the spatial sensor distinct from the physical-time derivative."""
    x = torch.tensor([[0.2, 0.4], [-0.3, 0.7]], dtype=torch.float64, requires_grad=True)
    y = x[:, :1] ** 2 + 3 * x[:, :1] * x[:, 1:]
    actual = diagnostic.solution_and_gradient(x, y).detach().numpy()
    expected = np.column_stack(
        (
            y.detach().numpy(),
            2 * x[:, 0].detach().numpy() + 3 * x[:, 1].detach().numpy(),
        )
    )
    np.testing.assert_allclose(actual, expected)


def test_reference_gradient_preserves_exact_times(config):
    """Recover a known spectral derivative and reject mismatched physical times."""
    x, times = np.linspace(-1, 1, 101), np.array([0.0, 0.495, 0.99])
    gradient = diagnostic.reference_gradient(config["problem"], x, times)
    expected = -np.pi * np.cos(np.pi * x)[None, :] * np.exp(-times[:, None])
    np.testing.assert_allclose(gradient, expected, atol=1e-8)
    with pytest.raises(ValueError, match="times differ"):
        diagnostic.reference_gradient(config["problem"], x, times + 0.001)


def test_plot_restores_each_archived_state(config, tmp_path, monkeypatch):
    """Plot distinct checkpoint gradients with matching saved points and no training."""
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostic, "CAMPAIGN", tmp_path / "campaign")
    monkeypatch.setattr(diagnostic, "SEEDS", (4002,))
    config["network"]["layers"] = [2, 1]
    config["methods"][diagnostic.METHOD] = {"sigma": 1e-4, "alpha": 1, "g_base": np.pi}
    run = diagnostic.CAMPAIGN / diagnostic.METHOD / "seed_4002"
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
    for index, (stage, _) in enumerate(diagnostic.STAGES):
        with torch.no_grad():
            model.net.linears[0].weight.copy_(
                torch.tensor([[float(index), 0.0]], dtype=torch.float64)
            )
            model.net.linears[0].bias.zero_()
        torch.save(model.net.state_dict(), run / "models" / f"{stage}.pt")
        np.savez(
            run / "points" / f"{stage}.npz", interior=np.array([[0.01 * index, 0.5]])
        )
    figures = []

    def capture(figure, path, **kwargs):
        """Retain the plotted fields for scientific alignment checks."""
        figures.append(figure)

    monkeypatch.setattr(diagnostic.plt.Figure, "savefig", capture)
    before = hashlib.sha256(
        (run / "models/phase_03_l-bfgs.pt").read_bytes()
    ).hexdigest()
    diagnostic.main()
    for index, ax in enumerate(figures[0].axes[:3]):
        np.testing.assert_allclose(
            ax.collections[0].get_array(), 1 / np.hypot(1, index / np.pi)
        )
        np.testing.assert_allclose(
            ax.collections[-1].get_offsets(), [[0.01 * index, 0.5]]
        )
    assert (
        hashlib.sha256((run / "models/phase_03_l-bfgs.pt").read_bytes()).hexdigest()
        == before
    )
