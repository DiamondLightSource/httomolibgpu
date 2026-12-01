import time
import cupy as cp
import numpy as np
from cupy.cuda import nvtx
import pytest
from numpy.testing import assert_allclose
from httomolibgpu.misc.morph import (
    sino_360_to_180,
    data_resampler,
    average_projection_frames,
)


@pytest.mark.parametrize(
    "overlap, rotation",
    [
        (-10, "left"),
        (110, "left"),
        (-10, "right"),
        (110, "right"),
        (0, "invalid"),
        (0, ""),
    ],
)
def test_sino_360_to_180_invalid(ensure_clean_memory, overlap, rotation):
    data = cp.ones((10, 10, 10), dtype=cp.float32)

    with pytest.raises(ValueError):
        sino_360_to_180(data, overlap, rotation)


@pytest.mark.parametrize("shape", [(10,), (10, 10)])
def test_sino_360_to_180_wrong_dims(ensure_clean_memory, shape):
    with pytest.raises(ValueError):
        sino_360_to_180(cp.ones(shape, dtype=cp.float32))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_data_resampler(data, axis, ensure_clean_memory):
    newshape = [60, 80]
    scaled_data = cp.asnumpy(
        data_resampler(data, newshape=newshape, axis=axis, interpolation="linear")
    )

    assert scaled_data.ndim == 3
    if axis == 0:
        assert scaled_data.shape == (180, newshape[0], newshape[1])
    if axis == 1:
        assert scaled_data.shape == (newshape[0], 128, newshape[1])
    if axis == 2:
        assert scaled_data.shape == (newshape[0], newshape[1], 160)
    from scipy.ndimage import zoom

    factors = np.array(scaled_data.shape) / np.array(data.shape)
    reference = zoom(data.get().astype(np.float32), factors, order=1)
    assert_allclose(scaled_data, reference, rtol=1e-5, atol=1e-4)
    assert scaled_data.dtype == np.float32
    assert scaled_data.flags.c_contiguous


@pytest.mark.parametrize("projection_averaging_factor", [1, 2, 3, 7])
def test_average_projection_frames_testdata(
    data, projection_averaging_factor, ensure_clean_memory
):
    averaged_data = cp.asnumpy(
        average_projection_frames(
            data, projection_averaging_factor=projection_averaging_factor
        )
    )

    assert averaged_data.ndim == 3

    if projection_averaging_factor == 1:
        assert averaged_data.shape == (180, 128, 160)
    if projection_averaging_factor == 2:
        assert averaged_data.shape == (90, 128, 160)
        assert_allclose(np.max(averaged_data), 1089)
    if projection_averaging_factor == 3:
        assert averaged_data.shape == (60, 128, 160)
        assert_allclose(np.max(averaged_data), 1070)
    if projection_averaging_factor == 7:
        assert averaged_data.shape == (26, 128, 160)
        assert_allclose(np.max(averaged_data), 1044)
    assert averaged_data.dtype == np.uint16
    assert averaged_data.flags.c_contiguous


@pytest.mark.parametrize("projection_averaging_factor", [2, 3])
def test_average_projection_frames_randdata(
    projection_averaging_factor, ensure_clean_memory
):
    data_host = (
        np.random.random_sample(size=(1801, 5, 2560)).astype(np.float32) * 2.0 + 0.001
    )
    data = cp.asarray(data_host, dtype=np.float32)

    averaged_data = cp.asnumpy(
        average_projection_frames(
            data, projection_averaging_factor=projection_averaging_factor
        )
    )

    assert averaged_data.ndim == 3

    if projection_averaging_factor == 2:
        assert averaged_data.shape == (901, 5, 2560)
    if projection_averaging_factor == 3:
        assert averaged_data.shape == (601, 5, 2560)
    assert averaged_data.dtype == np.float32
    assert averaged_data.flags.c_contiguous


@pytest.mark.parametrize("rotation", ["left", "right"])
@pytest.mark.perf
def test_sino_360_to_180_performance(ensure_clean_memory, rotation):
    # as this is just an index shuffling operation, the data itself doesn't matter
    data = cp.ones((1801, 400, 2560), dtype=np.float32)

    # do a cold run first
    sino_360_to_180(data, overlap=32, rotation=rotation)

    dev = cp.cuda.Device()
    dev.synchronize()

    start = time.perf_counter_ns()
    nvtx.RangePush("Core")
    for _ in range(10):
        sino_360_to_180(data, overlap=32, rotation=rotation)
    nvtx.RangePop()
    dev.synchronize()
    duration_ms = float(time.perf_counter_ns() - start) * 1e-6 / 10

    assert "performance in ms" == duration_ms


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("method", ["linear", "nearest"])
@pytest.mark.parametrize("dtype", [cp.float32, cp.uint16])
def test_resampling_to_the_same_shape_preserves_values(axis, method, dtype):
    data = cp.arange(120, dtype=dtype).reshape(4, 5, 6)
    newshape = [size for index, size in enumerate(data.shape) if index != axis]
    result = data_resampler(data, newshape, axis=axis, interpolation=method)
    assert_allclose(result.get(), data.get(), rtol=0, atol=0)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_resampling_a_linear_ramp_preserves_endpoints(axis):
    data = cp.arange(120, dtype=cp.float32).reshape(4, 5, 6)
    result = data_resampler(data, [7, 3], axis=axis)
    coordinates = []
    sizes = iter([7, 3])
    for index, size in enumerate(data.shape):
        coordinates.append(
            np.arange(size) if index == axis else np.linspace(0, size - 1, next(sizes))
        )
    z, y, x = np.meshgrid(*coordinates, indexing="ij")
    assert_allclose(result.get(), 30 * z + 6 * y + x, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "shape", [[], [2], [2, 3, 4], [0, 3], [-1, 3], [2.5, 3], [True, 3]]
)
def test_resampling_requires_two_positive_sizes(shape):
    with pytest.raises(ValueError, match="newshape"):
        data_resampler(cp.ones((3, 4, 5), dtype=cp.float32), shape)
