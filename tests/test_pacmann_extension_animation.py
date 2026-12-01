"""Check the prescribed fields and actual callbacks used in the math illustrations."""

import numpy as np
import pytest
from PIL import Image, ImageSequence

from scripts.illustrations import animate_pacmann_extensions as animation


def test_prescribed_derivatives():
    """Match residual derivatives to finite differences and the solution sensor to its formula."""
    points = np.array([[-0.3, 0.1], [0.1, 0.7], [0.0, 0.8]])

    def squared_residual(values):
        """Return the squared prescribed residual at the supplied coordinates."""
        x, t = values.T
        return (0.03 + (0.3 + 0.7 * t) * np.exp(-0.5 * (x / 0.25) ** 2)) ** 2

    expected = np.empty_like(points)
    for coordinate in range(2):
        offset = np.zeros_like(points)
        offset[:, coordinate] = 1e-6
        expected[:, coordinate] = (
            squared_residual(points + offset) - squared_residual(points - offset)
        ) / 2e-6
    np.testing.assert_allclose(
        animation.predict(points, animation.residual_gradient),
        expected,
        rtol=1e-8,
        atol=1e-9,
    )

    def spatial_gradient(inputs, outputs):
        """Return the solution gradient used by the adaptive callback."""
        return animation.dde.grad.jacobian(outputs, inputs, i=0, j=0)

    width = animation.G_BASE * (1 + 4 * points[:, 1])
    expected_sensor = -width / np.cosh(width * points[:, 0]) ** 2
    np.testing.assert_allclose(
        animation.predict(points, spatial_gradient).ravel(), expected_sensor
    )


@pytest.mark.parametrize("sigma", [0, 0.025])
def test_matched_callback_controls(monkeypatch, sigma):
    """Preserve the initial design and domain, and recover plain PACMANN at zero noise."""
    monkeypatch.setattr(animation, "POINT_COUNT", 24)
    monkeypatch.setattr(animation, "UPDATES", 3)
    monkeypatch.setattr(animation, "COORDINATE_STEPS", 3)
    monkeypatch.setattr(animation, "SIGMA", sigma)
    histories = animation.record_dynamics()
    for history in histories:
        assert history.shape == (4, 24, 2)
        np.testing.assert_array_equal(history[0], histories[0][0])
        assert np.isfinite(history).all()
        assert np.all(np.abs(history[:, :, 0]) <= 1)
        assert np.all((history[:, :, 1] >= 0) & (history[:, :, 1] <= 1))
    if sigma == 0:
        np.testing.assert_array_equal(histories[0], histories[1])
        np.testing.assert_array_equal(histories[0], histories[2])
    else:
        assert not np.array_equal(histories[1], histories[2])


def test_animation_exports(tmp_path, monkeypatch):
    """Save looping individual and paired GIFs with corresponding PDF animation frames."""
    monkeypatch.setattr(animation, "POINT_COUNT", 20)
    monkeypatch.setattr(animation, "UPDATES", 2)
    monkeypatch.setattr(animation, "COORDINATE_STEPS", 2)
    monkeypatch.setattr(animation, "FPS", 2)
    monkeypatch.setattr(animation, "OUTPUT", tmp_path)
    animation.main()
    for name in (
        "pacmann_motion",
        "constant_diffusion_motion",
        "adaptive_diffusion_motion",
    ):
        with Image.open(tmp_path / f"{name}.gif") as gif:
            assert gif.info["loop"] == 0
            assert len(list(ImageSequence.Iterator(gif))) == 3
        assert (tmp_path / f"{name}_frames.pdf").read_bytes().startswith(b"%PDF-")
