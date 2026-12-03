"""FBP releases filter caches before ASTRA's native backprojection allocation."""

from unittest.mock import MagicMock

import cupy as cp
import numpy as np

from httomolibgpu.recon import algorithm


def test_fbp_releases_fft_caches_before_backprojection(monkeypatch):
    data = cp.ones((3, 2, 16), dtype=cp.float32)
    reconstructor = MagicMock()
    reconstructor.__enter__.return_value = reconstructor
    reconstructor.FBP.return_value = cp.ones((2, 16, 16), dtype=cp.float32)
    monkeypatch.setattr(
        algorithm, "DirectReconstructor", MagicMock(return_value=reconstructor)
    )
    result = algorithm.FBP3d_tomobar(data, np.arange(3.0), detector_pad=100)
    assert reconstructor.FBP.call_args.kwargs["clear_gpu_cache"] is True
    assert result.shape == (16, 2, 16)
