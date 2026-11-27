"""Plot adaptive noise attenuation and saved points around a displaced front."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml
from scipy.interpolate import BarycentricInterpolator

from scripts.analysis.characterize_burgers_references import (
    characterize_reference,
    spatial_derivative,
)
from scripts.post_processing.analyze_burgers import (
    predict_batches,
    reconstruct_grid,
    solution_errors,
)
from src.burgers import build_model

# Import DeepXDE after src selects the PyTorch backend.
import deepxde as dde  # isort: skip
from deepxde import config as dde_config  # isort: skip

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "output/burgers/burgers_nu_0p0031830989_10seed"
METHOD = "pacmann_adaptive_diffusion"
SEEDS = (4002, 4007)
STAGES = (
    ("phase_03_l-bfgs", "Phase 3: L-BFGS endpoint"),
    ("phase_04_adam", "Phase 4: Adam endpoint"),
    ("phase_04_l-bfgs", "Phase 4: L-BFGS endpoint"),
)


def solution_and_gradient(x, y):
    """Return the predicted solution and its spatial derivative together."""
    return torch.cat((y, dde.grad.jacobian(y, x, i=0, j=0)), dim=1)


def reference_gradient(problem, x, times):
    """Evaluate the native reference's spectral derivative at exact saved times."""
    native_x, native_times, solution, _, _ = characterize_reference(problem)
    if not np.array_equal(times, native_times):
        raise ValueError("Checkpoint and reference evaluation times differ")
    gradient = spatial_derivative(native_x, solution)
    weights = (-1.0) ** np.arange(len(native_x))
    weights[[0, -1]] *= 0.5
    return BarycentricInterpolator(native_x, gradient, axis=1, wi=weights)(x)


def main():
    """Restore six checkpoints and plot their implied attenuation without training."""
    torch.set_num_threads(1)
    torch.set_default_device("cpu")
    dde_config.set_default_float("float64")
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(
        len(SEEDS),
        len(STAGES),
        figsize=(14, 8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    common = None
    for row, seed in enumerate(SEEDS):
        run = CAMPAIGN / METHOD / f"seed_{seed}"
        config = yaml.safe_load((run / "config.yaml").read_text())
        settings = config["methods"][METHOD]
        controls = (config["problem"], config["network"], settings)
        if common is not None and controls != common:
            raise ValueError(
                "Checkpoint examples must share problem and sampler settings"
            )
        common = controls
        metadata = json.loads((run / "metadata.json").read_text())
        path = ROOT / config["problem"]["reference_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
            raise ValueError("Reference fingerprint differs from the archived run")
        with np.load(run / "predictions.npz", allow_pickle=False) as saved:
            coordinates, reference = saved["coordinates"], saved["reference"]
            x, times, _, _ = reconstruct_grid(saved)
        xx, tt = np.meshgrid(x, times)
        reference_ux = reference_gradient(config["problem"], x, times)
        front = (tt >= 0.4) & (np.abs(reference_ux) >= 5 * np.pi)
        threshold = settings["alpha"] * settings["g_base"]
        model, _ = build_model(config["problem"], config["network"])
        # Initialize prediction functions without taking optimizer steps.
        model.compile("adam", lr=config["training"]["learning_rate"])

        for column, (stage, caption) in enumerate(STAGES):
            model.net.load_state_dict(
                torch.load(
                    run / "models" / f"{stage}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            values = predict_batches(
                model,
                coordinates,
                config["evaluation"]["batch_size"],
                operator=solution_and_gradient,
            )
            prediction = values[:, :1]
            gradient = values[:, 1].reshape(xx.shape)
            # Reconstruct the sampler's amplitude factor at this saved network state.
            multiplier = 1 / np.hypot(1, np.abs(gradient) / threshold)
            error = 100 * solution_errors(reference, prediction)["final_relative_l2"]
            with np.load(run / "points" / f"{stage}.npz", allow_pickle=False) as saved:
                points = saved["interior"]
            ax = axes[row, column]
            image = ax.pcolormesh(
                x,
                times,
                multiplier,
                shading="nearest",
                cmap="cividis",
                vmin=0,
                vmax=1,
                rasterized=True,
            )
            ax.contour(
                x,
                times,
                np.abs(reference_ux),
                levels=[5 * np.pi],
                colors="white",
                linewidths=1.3,
                linestyles="--",
            )
            ax.scatter(points[:, 0], points[:, 1], s=4, color="black", lw=0, alpha=0.7)
            ax.set(
                title=f"{caption}\nSolution L2 = {error:.4g}%",
                xlim=(-0.12, 0.2),
                ylim=config["problem"]["t_bounds"],
            )
            if row == len(SEEDS) - 1:
                ax.set_xlabel("Position x")
            if column == 0:
                ax.set_ylabel(f"Seed {seed}\nPhysical time t")
            ax.grid(color="white", alpha=0.25)
            if front.any():
                print(
                    f"Seed {seed}, {stage}: L2 = {error:.6g}%; front mean amplitude = {multiplier[front].mean():.6g}"
                )

    # Label L-BFGS panels as reconstructed responses: that stage applies no noise.
    fig.subplots_adjust(
        left=0.075, right=0.91, bottom=0.12, top=0.85, wspace=0.13, hspace=0.3
    )
    fig.colorbar(
        image,
        cax=fig.add_axes((0.93, 0.16, 0.015, 0.65)),
        label="Remaining noise amplitude (0 = off, 1 = full)",
    )
    fig.suptitle(
        "Attenuation follows the predicted front, including a displaced front",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        "White dashed outline: reference |∂u/∂x| = 5π. Black dots: saved interior PDE points.",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.035,
        "Maps reconstruct the controller response at saved weights. L-BFGS holds points fixed and applies no diffusion.",
        ha="center",
        fontsize=10,
    )
    output = CAMPAIGN / "diagnostics/adaptive_diffusion_attenuation.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
