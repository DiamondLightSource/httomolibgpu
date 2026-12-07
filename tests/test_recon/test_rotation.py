import time
import cupy as cp
from cupy.cuda import nvtx
from cupyx.scipy.ndimage import shift
import numpy as np
import pytest
from httomolibgpu.prep.normalize import dark_flat_field_correction
from httomolibgpu.recon.rotation import (
    _calculate_chunks,
    find_center_360,
    find_center_metric_recon,
    find_center_vo,
    find_center_pc,
)
from numpy.testing import assert_allclose


def test_find_center_vo(data, flats, darks):
    data_normalize = dark_flat_field_correction(cp.copy(data), flats, darks)

    # --- testing the center of rotation on tomo_standard ---#
    cor = find_center_vo(
        data_normalize,
        average_radius=0,
    )

    data = None  #: free up GPU memory
    assert_allclose(cor, 79.5)


@pytest.mark.parametrize(
    "metric",
    [
        "tv",
        "entropy",
        "sharpness",
    ],
)
def test_find_center_metric_recon(data, host_angles, flats, darks, metric):
    data_normalize = dark_flat_field_correction(cp.copy(data), flats, darks)

    # --- testing the center of rotation on tomo_standard ---#
    cor = find_center_metric_recon(
        data_normalize,
        angles=host_angles,
        metric_type=metric,
        range=10,
        step=0.5,
        reconstruction_method="LPRec3d_tomobar",
        ind=64,
        gaussian_filter_sigma=2.0,
        squared_mask_x_y_size=[20, 20, 20],
    )

    data = None
    if metric == "tv":
        assert_allclose(cor, 88.0)
    elif metric == "entropy":
        assert_allclose(cor, 81.5)
    elif metric == "sharpness":
        assert_allclose(cor, 84.5)


def test_find_center_vo_ones(ensure_clean_memory):
    mat = cp.ones(shape=(103, 450, 230), dtype=cp.float32)
    cor = find_center_vo(mat)

    assert_allclose(cor, 58)
    mat = None  #: free up GPU memory


def test_find_center_vo_random(ensure_clean_memory):
    np.random.seed(12345)
    data_host = np.random.random_sample(size=(900, 1, 1280)).astype(np.float32) * 2.0
    data = cp.asarray(data_host, dtype=np.float32)
    cent = find_center_vo(data)
    assert_allclose(cent, 680.5)


def test_find_center_vo_calculate_chunks():
    # we need the split to fit into the available memory, and also make sure
    # that the last chunk is either the same or smaller than the previous ones
    # (so that we can re-use the same memory as for the previous chunks, incl. FFT plan)
    # Note: With shift_size = 100 bytes, we need 600 bytes per shift
    bytes_per_shift = 600
    assert _calculate_chunks(10, 100, 1000000) == [10]
    assert _calculate_chunks(10, 100, 10 * bytes_per_shift + 100) == [4, 8, 10]
    assert _calculate_chunks(10, 100, 5 * bytes_per_shift + 100) == [2, 4, 6, 8, 10]
    assert _calculate_chunks(10, 100, 7 * bytes_per_shift + 100) == [3, 6, 9, 10]
    assert _calculate_chunks(10, 100, 9 * bytes_per_shift + 100) == [4, 8, 10]
    assert _calculate_chunks(9, 100, 5 * bytes_per_shift + 100) == [2, 4, 6, 8, 9]
    assert _calculate_chunks(10, 100, 4 * bytes_per_shift + 100) == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
    ]


@pytest.mark.perf
def test_find_center_vo_performance():
    dev = cp.cuda.Device()
    data_host = np.random.random_sample(size=(1801, 5, 2560)).astype(np.float32) * 2.0
    data = cp.asarray(data_host, dtype=np.float32)

    # cold run first
    find_center_vo(data)

    start = time.perf_counter_ns()
    nvtx.RangePush("Core")
    for _ in range(10):
        find_center_vo(data)
    nvtx.RangePop()
    dev.synchronize()
    duration_ms = float(time.perf_counter_ns() - start) * 1e-6 / 10

    assert "performance in ms" == duration_ms


def test_find_center_360_data(data):
    eps = 1e-5
    cor, overlap, side, overlap_pos = find_center_360(data, norm=True, denoise=False)

    assert_allclose(cor, 160, rtol=eps)
    assert_allclose(overlap, 53.093666, rtol=eps)
    assert side == "right"
    assert_allclose(overlap_pos, 111.906334, rtol=eps)


def test_find_center_360_data2(data):
    eps = 1e-5
    cor, overlap, side, overlap_pos = find_center_360(
        data, ind=3, win_width=5, side="right", norm=True, denoise=False
    )
    assert_allclose(cor, 160, rtol=eps)
    assert_allclose(overlap, 16.9026184, rtol=eps)


def test_find_center_360_1D_raises(data):
    #: 360-degree sinogram must be a 3d array
    with pytest.raises(ValueError):
        find_center_360(data[:, 10, :])

    with pytest.raises(ValueError):
        find_center_360(cp.ones(10))


def test_find_center_360_raises_win_width(data):
    #  wrong win_width passed
    with pytest.raises(ValueError):
        find_center_360(data, win_width=True)


def test_find_center_360_raises_ind(data):
    #  wrong ind passed
    with pytest.raises(ValueError):
        find_center_360(data, ind="mid")


@pytest.mark.parametrize(
    "side",
    [
        ("side", 1),
        ("side", "lefft"),
        ("side", "rightt"),
    ],
)
def test_find_center_360_raises_side(data, side):
    #  wrong side passed
    with pytest.raises(ValueError):
        find_center_360(data, win_width=10, side=side)


def test_find_center_360_raises_denoise(data):
    #  wrong denoise passed
    with pytest.raises(ValueError):
        find_center_360(data, denoise="str")


def test_find_center_360_NaN_infs_raises(data, flats, darks):
    #: find_center_360 raises if the data with NaNs or Infs given
    data = data.astype(cp.float32)
    data[:] = cp.inf
    with pytest.raises(ValueError):
        find_center_360(data)
    data[:] = cp.nan
    with pytest.raises(ValueError):
        find_center_360(data)


@pytest.mark.perf
def test_find_center_360_performance(ensure_clean_memory):
    data = (
        cp.random.random_sample(size=(1801, 5, 2560)).astype(np.float32) * 2.0 + 0.001
    )

    # cold run
    find_center_360(data, use_overlap=True, norm=True, denoise=True)

    dev = cp.cuda.Device()
    dev.synchronize()

    start = time.perf_counter_ns()
    nvtx.RangePush("Core")
    for _ in range(10):
        # have to take copy, as data is modified in-place
        find_center_360(data, use_overlap=True, norm=True, denoise=True)
    nvtx.RangePop()
    dev.synchronize()

    duration_ms = float(time.perf_counter_ns() - start) * 1e-6 / 10

    assert "performance in ms" == duration_ms


def test_find_center_pc(data, flats, darks, ensure_clean_memory):
    data_normalize = dark_flat_field_correction(cp.copy(data), flats, darks)
    proj1 = data_normalize[0, :, :]
    proj2 = data_normalize[179, :, :]

    # --- testing the center of rotation on tomo_standard ---#
    cor = find_center_pc(proj1, proj2)

    assert_allclose(cor, 79.5, rtol=1e-7)


@pytest.mark.perf
def test_find_center_pc_performance(ensure_clean_memory):
    dev = cp.cuda.Device()
    data_host = np.random.random_sample(size=(1801, 2560, 5)).astype(np.float32) * 2.0
    data = cp.asarray(data_host, dtype=np.float32)[:, :, 3]
    shifted_data = shift(cp.fliplr(data), (0, 18.75), mode="reflect")

    # cold run first
    find_center_pc(data, shifted_data)

    start = time.perf_counter_ns()
    nvtx.RangePush("Core")
    for _ in range(10):
        find_center_pc(data, shifted_data)
    nvtx.RangePop()
    dev.synchronize()
    duration_ms = float(time.perf_counter_ns() - start) * 1e-6 / 10

    assert "performance in ms" == duration_ms


@pytest.mark.parametrize(
    "ind,radius,expected",
    [
        (None, 1, 106 / 3),
        (2, 1, 106 / 3),
        (0, 1, 1.5),
        (4, 1, 4.5),
        (-1, 1, 4.5),
        (2, 20, 112 / 5),
        (2, 0, 100),
    ],
)
def test_vo_search_receives_the_requested_row_average(
    monkeypatch, ind, radius, expected
):
    from httomolibgpu.recon import rotation

    seen = []

    def capture_sinogram(sinogram, *args, **kwargs):
        seen.append(sinogram.get())
        return sinogram

    monkeypatch.setattr(rotation, "gaussian_filter", capture_sinogram)
    monkeypatch.setattr(rotation, "_search_coarse", lambda *args: cp.float32(16))
    monkeypatch.setattr(rotation, "_search_fine", lambda *args: cp.float32(16))
    rows = cp.array([1, 2, 100, 4, 5], dtype=cp.float32)
    data = cp.broadcast_to(rows[None, :, None], (20, 5, 32)).copy()

    find_center_vo(data, ind=ind, average_radius=radius)

    assert len(seen) == 2
    for sinogram in seen:
        assert sinogram.shape == (20, 32)
        assert_allclose(sinogram, expected)


@pytest.mark.parametrize("options", [{"ind": 5}, {"ind": -6}, {"average_radius": -1}])
def test_vo_rejects_invalid_row_selection(options):
    with pytest.raises(ValueError, match="ind|average_radius"):
        find_center_vo(cp.ones((20, 5, 32), dtype=cp.float32), **options)
