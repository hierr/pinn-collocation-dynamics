"""Illustrate PACMANN, constant noise, and local attenuation on prescribed fields.

Run with ``venv/bin/python -m scripts.illustrations.animate_pacmann_extensions``.
The actual sampling callbacks move the points; no PINN is trained. Enlarged
movement and noise scales make the mechanism visible in the presentation.
"""

import copy
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from src.sampling import PacmannAdam, PacmannAdaptiveDiffusion, PacmannDiffusion

import deepxde as dde  # isort: skip - src selects the backend first
from deepxde import config as dde_config  # isort: skip

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/presentation_adaptive_diffusion/figures"
POINT_COUNT = 100
UPDATES = 35
FPS = 6
COORDINATE_STEPS = 15
STEP_SIZE = 0.002
SIGMA = 0.025
ALPHA = 0.5
G_BASE = np.pi
SEED = 42


def residual_gradient(inputs, outputs):
    """Return the analytic coordinate gradient of the prescribed squared residual."""
    x, t = inputs[:, :1], inputs[:, 1:2]
    ridge = torch.exp(-0.5 * (x / 0.25) ** 2)
    residual = 0.03 + (0.3 + 0.7 * t) * ridge
    return (
        2
        * residual
        * torch.cat((-(0.3 + 0.7 * t) * ridge * x / 0.25**2, 0.7 * ridge), dim=1)
    )


def predict(points, operator):
    """Evaluate the requested operator on a fixed analytic solution profile."""
    inputs = torch.tensor(points, dtype=torch.float64, requires_grad=True)
    x, t = inputs[:, :1], inputs[:, 1:2]
    solution = -torch.tanh(G_BASE * (1 + 4 * t) * x)
    values = operator(inputs, solution).detach().numpy()
    dde.grad.clear()
    return values


def record_dynamics():
    """Record three actual callbacks with matched initial points and noise streams."""
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    dde_config.set_default_float("float64")
    dde_config.set_random_seed(SEED)
    domain = dde.geometry.GeometryXTime(
        dde.geometry.Interval(-1, 1), dde.geometry.TimeDomain(0, 1)
    )
    data = dde.data.TimePDE(
        domain, None, [], num_domain=POINT_COUNT, train_distribution="Hammersley"
    )
    data.replace_with_anchors(data.train_points().copy())
    settings: dict = {
        "interior_points": POINT_COUNT,
        "residual_gradient": residual_gradient,
        "period": 1,
        "coordinate_steps": COORDINATE_STEPS,
        "step_size": STEP_SIZE,
        "betas": (0.9, 0.999),
        "epsilon": 1e-7,
    }
    noise: dict = {"sigma": SIGMA, "domain_widths": (2, 1), "seed": SEED}
    samplers = (
        PacmannAdam(**settings),
        PacmannDiffusion(**settings, **noise),
        PacmannAdaptiveDiffusion(**settings, **noise, alpha=ALPHA, g_base=G_BASE),
    )

    # Reuse initial points and reset replacement randomness for each method.
    histories = []
    for sampler in samplers:
        dde_config.set_random_seed(SEED)
        sampler.model = SimpleNamespace(
            data=copy.deepcopy(data), predict=predict, opt_name="adam"
        )
        history = [sampler.model.data.train_x_all.copy()]
        for _ in range(UPDATES):
            sampler.on_epoch_end()
            history.append(sampler.model.data.train_x_all.copy())
        histories.append(np.stack(history))
    return histories


def main():
    """Save two individual movement GIFs and a paired attenuation GIF with PDF frames."""
    histories = record_dynamics()
    x, t = np.linspace(-1, 1, 180), np.linspace(0, 1, 120)
    xx, tt = np.meshgrid(x, t)
    magnitude = 0.03 + (0.3 + 0.7 * tt) * np.exp(-0.5 * (xx / 0.25) ** 2)
    gradient = G_BASE * (1 + 4 * tt) / np.cosh(G_BASE * (1 + 4 * tt) * xx) ** 2
    multiplier = 1 / np.hypot(1, gradient / (ALPHA * G_BASE))
    warm = matplotlib.colors.LinearSegmentedColormap.from_list(
        "residual", ["#fffdf6", "#fee8ac", "#fdbb6c", "#ef795c"]
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # The individual views show residual ascent; the paired view shows noise amplitude.
    for name, indices, titles in (
        ("pacmann_motion", (0,), ("PACMANN",)),
        ("constant_diffusion_motion", (1,), ("PACMANN + constant diffusion",)),
        ("adaptive_diffusion_motion", (1, 2), ("Constant noise", "Attenuated noise")),
    ):
        paired = len(indices) == 2
        fig, axes = plt.subplots(
            1, len(indices), figsize=(7.2 if paired else 3.7, 3.5), squeeze=False
        )
        canvas = FigureCanvasAgg(fig)
        fig.subplots_adjust(
            left=0.09,
            right=0.86 if paired else 0.96,
            bottom=0.18,
            top=0.85,
            wspace=0.20,
        )
        scatters = []
        for ax, index, title in zip(axes.flat, indices, titles):
            field = np.ones_like(multiplier) if index == 1 else multiplier
            image = ax.pcolormesh(
                x,
                t,
                field if paired else magnitude,
                shading="nearest",
                cmap="cividis" if paired else warm,
                vmin=0,
                vmax=1.05 if not paired else 1,
                rasterized=True,
            )
            scatter = ax.scatter([], [], s=9, color="black", zorder=3)
            scatters.append(scatter)
            ax.set(
                xlim=(-1, 1),
                ylim=(0, 1),
                xlabel="x",
                xticks=[-1, 0, 1],
                yticks=[0, 0.5, 1],
            )
            ax.set_title(title, fontsize=12, weight="semibold")
            ax.tick_params(labelsize=10)
            ax.grid(alpha=0.2, linewidth=0.4)
        axes[0, 0].set_ylabel("t")
        if paired:
            fig.colorbar(
                image,
                cax=fig.add_axes((0.89, 0.18, 0.02, 0.67)),
                label="Remaining noise amplitude",
            )
        counter = fig.text(0.5, 0.025, "", ha="center", fontsize=10)

        # Save callback endpoints with a common palette and matching PDF timing.
        frames = []
        palette = None
        with PdfPages(OUTPUT / f"{name}_frames.pdf") as pdf:
            for update in range(UPDATES + 1):
                for scatter, index in zip(scatters, indices):
                    scatter.set_offsets(histories[index][update])
                counter.set_text(f"Sampling update {update} / {UPDATES}")
                canvas.draw()
                frame = Image.fromarray(np.asarray(canvas.buffer_rgba())[:, :, :3])
                if palette is None:
                    palette = frame.quantize(colors=256)
                frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
                repeats = 1 + (
                    FPS if update == 0 else 2 * FPS if update == UPDATES else 0
                )
                for _ in range(repeats):
                    pdf.savefig(fig, dpi=100)
        durations = [round(1000 / FPS)] * len(frames)
        durations[0] += 1000
        durations[-1] += 2000
        frames[0].save(
            OUTPUT / f"{name}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
            disposal=1,
        )
        plt.close(fig)
        print(f"Saved {name}.gif and matching PDF frames")


if __name__ == "__main__":
    main()
