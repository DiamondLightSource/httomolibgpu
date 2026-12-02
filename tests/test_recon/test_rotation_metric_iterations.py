"""Iteration defaults and overrides for reconstruction-based centre searches."""

from unittest.mock import Mock

import cupy as cp
import numpy as np
import pytest

from httomolibgpu.recon import rotation


@pytest.mark.parametrize(
    "method,default", [("SIRT3d_tomobar", 100), ("CGLS3d_tomobar", 15)]
)
@pytest.mark.parametrize(
    "options",
    [{}, {"recon_iterations": None}, {"recon_iterations": 1}, {"recon_iterations": 7}],
)
def test_iteration_count_is_forwarded_for_every_candidate(
    monkeypatch, method, default, options
):
    data = cp.ones((17, 2, 32), dtype=cp.float32)
    angles = np.linspace(0, np.pi, data.shape[0], endpoint=False)
    reconstruction = Mock(return_value=cp.ones((32, 1, 32), dtype=cp.float32))
    monkeypatch.setattr(rotation, method, reconstruction)

    centre = rotation.find_center_metric_recon(
        data, angles, reconstruction_method=method, range=1, step=1, **options
    )

    assert centre == 15
    assert reconstruction.call_count == 3
    expected = options.get("recon_iterations")
    if expected is None:
        expected = default
    assert [call.kwargs["iterations"] for call in reconstruction.call_args_list] == [
        expected
    ] * 3
    assert [call.kwargs["center"] for call in reconstruction.call_args_list] == [
        15,
        16,
        17,
    ]


@pytest.mark.parametrize("method", ["SIRT3d_tomobar", "CGLS3d_tomobar"])
@pytest.mark.parametrize("iterations", [None, 1])
def test_iterative_centre_search_runs_with_defaults_and_explicit_iterations(
    method, iterations
):
    data = cp.asarray(np.random.default_rng(42).random((17, 1, 32), dtype=np.float32))
    angles = np.linspace(0, np.pi, data.shape[0], endpoint=False)

    centre = rotation.find_center_metric_recon(
        data,
        angles,
        reconstruction_method=method,
        recon_iterations=iterations,
        range=1,
        step=1,
    )

    assert np.isfinite(centre)
    assert centre in (15, 16, 17)
