"""Illustrate the selected diffusion controller at three saved Adam endpoints."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

from scripts.analysis.diagnose_burgers_adaptive_diffusion import solution_and_gradient
from scripts.post_processing.analyze_burgers import predict_batches, reconstruct_grid
from src.burgers import build_model

from deepxde import config as dde_config  # isort: skip

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "output/burgers/burgers_nu_0p0031830989_alpha_0p5_10seed"
METHOD = "pacmann_adaptive_diffusion"
# Illustrate the first planned seed; do not select it by final error.
SEED = 4000
PHASES = (1, 3, 5)
OUTPUT = ROOT / "docs/figures/burgers_adaptive_diffusion/attenuation_seed_4000.png"


def main():
    """Restore the saved Adam weights and overlay matching points on attenuation maps."""
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    dde_config.set_default_float("float64")
    run = CAMPAIGN / METHOD / f"seed_{SEED}"
    config = yaml.safe_load((run / "config.yaml").read_text())
    metadata = json.loads((run / "metadata.json").read_text())
    reference_path = ROOT / config["problem"]["reference_path"]
    if (
        hashlib.sha256(reference_path.read_bytes()).hexdigest()
        != metadata["dataset_sha256"]
    ):
        raise ValueError("Reference differs from the archived run")
    settings = config["methods"][METHOD]
    threshold = settings["alpha"] * settings["g_base"]
    with np.load(run / "predictions.npz", allow_pickle=False) as saved:
        coordinates = saved["coordinates"]
        x, times, _, _ = reconstruct_grid(saved)
    model, _ = build_model(config["problem"], config["network"])
    model.compile("adam", lr=config["training"]["learning_rate"])
    fig, axes = plt.subplots(
        1, len(PHASES), figsize=(11.5, 4.3), sharex=True, sharey=True
    )

    # Reconstruct the controller response at each saved network, not historical noise draws.
    for ax, phase in zip(np.atleast_1d(axes), PHASES):
        stage = f"phase_{phase:02d}_adam"
        model.net.load_state_dict(
            torch.load(
                run / "models" / f"{stage}.pt", map_location="cpu", weights_only=True
            )
        )
        values = predict_batches(
            model,
            coordinates,
            config["evaluation"]["batch_size"],
            operator=solution_and_gradient,
        )
        amplitude = (1 / np.hypot(1, np.abs(values[:, 1]) / threshold)).reshape(
            len(times), len(x)
        )
        with np.load(run / "points" / f"{stage}.npz", allow_pickle=False) as saved:
            points = saved["interior"]
        image = ax.pcolormesh(
            x,
            times,
            amplitude,
            shading="nearest",
            cmap="cividis",
            vmin=0,
            vmax=1,
            rasterized=True,
        )
        ax.scatter(points[:, 0], points[:, 1], s=1.5, color="black", alpha=0.4, lw=0)
        ax.set(
            xlim=(-0.15, 0.15), ylim=config["problem"]["t_bounds"], xlabel="Position x"
        )
        ax.set_title(f"Phase {phase}: Adam endpoint", fontsize=13, weight="semibold")
        ax.tick_params(labelsize=12)
        ax.grid(color="white", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("Physical time t", fontsize=13)
    fig.subplots_adjust(left=0.07, right=0.86, bottom=0.16, top=0.83, wspace=0.15)
    fig.colorbar(
        image,
        cax=fig.add_axes((0.89, 0.16, 0.018, 0.67)),
        label="Remaining noise amplitude",
    )
    fig.suptitle(
        "Reconstructed gradient-dependent attenuation",
        fontsize=17,
        weight="semibold",
        y=0.98,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200)
    plt.close(fig)
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
