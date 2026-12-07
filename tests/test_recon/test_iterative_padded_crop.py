"""Padded iterative output must equal a crop of the full working-grid solve."""

import cupy as cp
import numpy as np
import pytest

from httomolibgpu.recon import algorithm


@pytest.mark.parametrize("method", ["SIRT", "CGLS", "FISTA", "ADMM", "OSEM"])
@pytest.mark.parametrize("padding", [3, True])
def test_iterative_central_crop_matches_full_working_solve(
    method, padding, ensure_clean_memory
):
    data = cp.ones((16, 3, 17), dtype=cp.float32)
    angles = np.linspace(0, np.pi, 16, endpoint=False)
    pixels = algorithm._resolve_detector_padding(17, padding)
    working = 17 + 2 * pixels
    options = dict(
        detector_pad=padding, iterations=2, recon_mask_radius=2.0, nonnegativity=True
    )
    if method in ("FISTA", "OSEM"):
        options["subsets_number"] = 3
    if method in ("FISTA", "ADMM", "OSEM"):
        options.update(regularisation_parameter=1e-4, regularisation_iterations=3)
    function = getattr(algorithm, method + "3d_tomobar")
    cp.random.seed(12)
    cropped = function(data, angles, recon_size=12, **options)
    cp.random.seed(12)
    full = function(data, angles, recon_size=working, **options)
    offset = (working - 12) // 2
    np.testing.assert_allclose(
        cropped.get(),
        full[offset : offset + 12, :, offset : offset + 12].get(),
        rtol=1e-5,
        atol=1e-6,
    )
    assert cropped.shape == (12, 3, 12)
    assert full.shape == (working, 3, working)


def test_cgls_expanded_grid_reduces_edge_extrapolation_rim(ensure_clean_memory):
    """Nonzero extrapolated projections must not accumulate on the output edge."""
    width = 96
    angles = np.linspace(0, np.pi, 180, endpoint=False)
    center = (width - 1) / 2
    scan, grid, padding = algorithm._build_reconstruction_geometry(
        (180, 3, width), angles, center, True
    )
    y, x = cp.mgrid[:width, :width]
    radius = cp.sqrt((x - center) ** 2 + (y - center) ** 2)
    truth = cp.broadcast_to(
        ((radius > 25) & (radius < 36)).astype(cp.float32), (3, width, width)
    ).copy()
    with algorithm.IterativeReconstructor(
        projection_geometry=scan,
        volume_geometry=grid,
        detector_padding=padding,
        backend="astra",
    ) as rec:
        data = cp.ascontiguousarray(rec.forward(truth).swapaxes(0, 1)) + 3
        unexpanded = rec.CGLS(
            data,
            input_axes=["angles", "detY", "detX"],
            iterations=15,
            nonnegativity=True,
            recon_mask_radius=2.0,
        )[1]
    corrected = algorithm.CGLS3d_tomobar(
        data,
        angles,
        center=center,
        detector_pad=True,
        iterations=15,
        nonnegativity=True,
        recon_mask_radius=2.0,
    )[:, 1, :]

    def rim_mean(image):
        return float(
            cp.concatenate((image[0], image[-1], image[:, 0], image[:, -1])).mean()
        )

    assert corrected.shape == (width, width)
    assert rim_mean(corrected) < 0.5 * rim_mean(unexpanded)
