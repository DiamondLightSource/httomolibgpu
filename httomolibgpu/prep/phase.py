#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2022 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 01 November 2022
# ---------------------------------------------------------------------------
"""Modules for phase retrieval and phase-contrast enhancement. For more detailed information, see :ref:`phase_contrast_module`.

* :func:`httomolibgpu.prep.phase.paganin_filter`

"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple, Union

import numpy as np

from httomolibgpu import cupywrapper
from httomolibgpu.misc.utils import (
    __check_if_data_3D_array,
    __check_if_data_correct_type,
    __check_variable_type,
)

cp = cupywrapper.cp
cupy_run = cupywrapper.cupy_run
next_fast_len = cupywrapper.next_fast_len


if cupy_run:
    from cupyx.scipy.fft import fft2, fftshift, ifft2
    from cupyx.scipy.fftpack import get_fft_plan
else:
    fft2 = cupywrapper._UnavailableGPU("fft2")
    ifft2 = cupywrapper._UnavailableGPU("ifft2")
    fftshift = cupywrapper._UnavailableGPU("fftshift")
    get_fft_plan = cupywrapper._UnavailableGPU("get_fft_plan")


__all__ = [
    "paganin_filter",
]


# This implementation originated from the TomoPy version. It has been modified to conform
# different unit standards and also control of the filter driven by 'delta/beta' ratio
# as opposed to 'alpha' in the TomoPy's implementation.
def paganin_filter(
    data: cp.ndarray,
    pixel_size: Union[float, int] = 1.28,
    distance: Union[float, int] = 1.0,
    energy: Union[float, int] = 53.0,
    ratio_delta_beta: Union[float, int] = 250,
    calculate_padding_value_method: Literal[
        "next_power_of_2", "next_fast_length", "use_pad_x_y"
    ] = "next_power_of_2",
    pad_x_y: Optional[list] = None,
    calc_peak_gpu_mem: bool = False,
    *,
    dtype: np.dtype = np.float32,
) -> cp.ndarray:
    """
    Perform single-material phase retrieval from flats/darks corrected tomographic measurements. For more detailed information, see :ref:`phase_contrast_module`.
    Also see :cite:`Paganin02` and :cite:`paganin2020boosting` for references.

    Parameters
    ----------
    data : cp.ndarray
        Dark/flat corrected transmission, before the negative logarithm,
        in (angles, detector rows, detector columns) order.
    pixel_size : float or int
        Positive finite detector pixel size (resolution) in micron units.
    distance : float or int
        Non-negative finite propagation distance from sample to detector in metres.
    energy : float or int
        Positive finite beam energy in keV.
    ratio_delta_beta : float or int
        Non-negative finite ratio of delta/beta, where delta is the phase shift and real part of the complex material refractive index and beta is the absorption.
    calculate_padding_value_method: str
        Method to calculate the padded size of the input data. Accepted values
        are 'next_power_of_2', 'next_fast_length' and 'use_pad_x_y'.
    pad_x_y : list of int, optional
        Padding values in pixels horizontally and vertically. Must be None,
        unless calculate_padding_value_method is 'use_pad_x_y'.
    calc_peak_gpu_mem: bool
        Return estimated peak array memory for a shape tuple instead of filtering.
    dtype : object, optional
        Input storage dtype for shape-only memory estimation, default float32.
        Ignored when filtering an array; its own dtype is used.

    Returns
    -------
    cp.ndarray
        Float32 phase-retrieved attenuation projections with the input shape.
        Values are dimensionless and already include the negative logarithm.

    Notes
    -----
    The returned projection p is the negative logarithm of the filtered,
    normalised transmission. Pass it directly to a transmission reconstruction
    method without applying minus_log again.

    For a homogeneous material, projected thickness is p divided by the
    material's linear attenuation coefficient at the beam energy. This
    conversion is not performed by the function. The delta/beta ratio alone
    does not determine that attenuation coefficient; independent material
    information is required. See :ref:`phase_contrast_module` for the equations
    and units.
    """
    cupywrapper.require_gpu("paganin_filter")
    ### Data and parameters checks ###
    methods_name = "paganin_filter"
    __check_variable_type(pixel_size, [int, float], "pixel_size", [], methods_name)
    __check_variable_type(distance, [int, float], "distance", [], methods_name)
    __check_variable_type(energy, [int, float], "energy", [], methods_name)
    __check_variable_type(
        ratio_delta_beta, [int, float], "ratio_delta_beta", [], methods_name
    )
    __check_variable_type(
        calculate_padding_value_method,
        [str],
        "calculate_padding_value_method",
        ["next_power_of_2", "next_fast_length", "use_pad_x_y"],
        methods_name,
    )
    for name, value in (("pixel_size", pixel_size), ("energy", energy)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    for name, value in (("distance", distance), ("ratio_delta_beta", ratio_delta_beta)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be non-negative and finite")

    __check_variable_type(pad_x_y, [list, type(None)], "pad_x_y", [], methods_name)
    __check_variable_type(
        calc_peak_gpu_mem, [bool], "calc_peak_gpu_mem", [], methods_name
    )
    ###################################

    if calc_peak_gpu_mem:
        return _estimate_paganin_memory(
            data, dtype, calculate_padding_value_method, pad_x_y
        )
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32", "uint16"], methods_name=methods_name
    )
    dz_orig, dy_orig, dx_orig = data.shape
    padded_data, pad_tup = _pad_projections(
        data, calculate_padding_value_method, pad_x_y
    )
    dz, dy, dx = padded_data.shape
    padded_data = cp.asarray(padded_data, dtype=cp.complex64)
    fft_plan = get_fft_plan(padded_data, axes=(-2, -1))
    with fft_plan:
        fft_data = fft2(padded_data, axes=(-2, -1), overwrite_x=True)
    del padded_data
    del fft_plan

    # calculate alpha constant
    alpha = _calculate_alpha(energy, distance / 1e-6, ratio_delta_beta)

    # Compute the reciprocal grid
    indx = _reciprocal_coord(pixel_size, dy)
    indy = _reciprocal_coord(pixel_size, dx)

    # Build and normalise the Lorentzian-type filter.
    phase_filter = fftshift(
        1.0
        / (
            1.0
            + alpha
            * cp.add.outer(cp.square(cp.asarray(indx)), cp.square(cp.asarray(indy)))
        )
    )
    phase_filter = phase_filter / phase_filter.max()
    fft_data *= phase_filter
    del phase_filter

    ifft_plan = get_fft_plan(fft_data, axes=(-2, -1))
    with ifft_plan:
        ifft_filtered_data = ifft2(fft_data, axes=(-2, -1), overwrite_x=True)
    del fft_data
    del ifft_plan

    # slicing indices for cropping
    slc_indices = (
        slice(pad_tup[0][0], pad_tup[0][0] + dz_orig, 1),
        slice(pad_tup[1][0], pad_tup[1][0] + dy_orig, 1),
        slice(pad_tup[2][0], pad_tup[2][0] + dx_orig, 1),
    )

    # crop the padded filtered data:
    # .real should not be used for now, see: https://github.com/cupy/cupy/issues/9750
    data = ifft_filtered_data[slc_indices].astype(cp.float32)
    del ifft_filtered_data

    # taking the negative log
    _log_kernel = cp.ElementwiseKernel(
        "C data",
        "C out",
        "out = -log(data)",
        name="log_kernel",
    )

    return _log_kernel(data)


def _estimate_paganin_memory(shape, dtype, padding_method, pad_x_y):
    """Bound rounded live arrays and exact batched cuFFT workspace.

    Only the cuFFT plan workspace is allocated during estimation, never an
    image stack. Forward and inverse plans have the same C2C layout and are
    released sequentially. Context, compilation and unused pool blocks are
    outside this array-memory estimate.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.uint16), np.dtype(np.float32)):
        raise ValueError("paganin_filter requires uint16 or float32")
    shape = tuple(int(size) for size in shape)
    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise ValueError("paganin_filter requires a positive 3D shape")
    pads = _calculate_pad_size(shape, padding_method, pad_x_y)
    batch, height, width = (
        size + left + right for size, (left, right) in zip(shape, pads)
    )
    if min(batch, height, width) <= 0:
        raise ValueError("padded dimensions must be positive")

    def rounded(size):
        return ((int(size) + 511) // 512) * 512

    original = rounded(math.prod(shape) * dtype.itemsize)
    padded = rounded(batch * height * width * dtype.itemsize)
    spectrum = rounded(batch * height * width * 8)
    output = rounded(math.prod(shape) * 4)
    plane = rounded(height * width * 4)
    # Match get_fft_plan for contiguous complex64 stacks over the last axes.
    # PlanNd allocates workspace but needs no input/output image allocation.
    dimensions = (height, width)
    distance = height * width
    plan = cp.cuda.cufft.PlanNd(
        dimensions,
        dimensions,
        1,
        distance,
        dimensions,
        1,
        distance,
        cp.cuda.cufft.CUFFT_C2C,
        batch,
        "C",
        2,
        None,
    )
    workspace = rounded(plan.work_area.mem.size)
    del plan

    # Padding can copy an aliased edge before broadcasting it. This allowance
    # covers the larger horizontal/vertical boundary across all frames.
    edge = (
        rounded(batch * max(height, width) * dtype.itemsize)
        if any(left or right for left, right in pads)
        else 0
    )
    # Coordinate uploads/squares can coexist with the outer-sum plane. Later
    # normalisation holds old/new filters and the maximum scalar together.
    # Reserve small reduction metadata/temporaries separately from pool sizes.
    filter_scratch = (
        max(
            2 * rounded(height * 4) + 2 * rounded(width * 4) + plane,
            2 * plane + rounded(4),
        )
        + 8 * 512
    )
    peak = max(
        original + padded + edge,
        original + padded + spectrum,
        original + spectrum + workspace,
        original + spectrum + filter_scratch,
        original + spectrum + output,
        original + 2 * output,
    )
    return int(peak)


def _calculate_alpha(energy, distance_micron, ratio_delta_beta):
    return (
        _wavelength_micron(energy) * distance_micron / (4 * math.pi)
    ) * ratio_delta_beta


def _shift_bit_length(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _calculate_pad_size(
    datashape: tuple,
    calculate_padding_value_method: Literal[
        "next_power_of_2", "next_fast_length", "use_pad_x_y"
    ],
    pad_x_y: Optional[list],
) -> list:
    """Calculating the padding size

    Args:
        datashape (tuple):
            the shape of the 3D data
        calculate_padding_value_method: str
            Method to calculate the padded size of the input data. Accepted values are 'next_power_of_2', 'next_fast_length' and 'use_pad_x_y`.
        pad_x_y (int, int) | None:
            Padding values in pixels horizontally and vertically. Must be None, unless `calculate_padding_value_method` is 'use_pad_x_y'.

    Returns:
        list: the padded dimensions
    """
    if pad_x_y is not None and calculate_padding_value_method != "use_pad_x_y":
        raise ValueError(
            'calculate_padding_value_method must be "use_pad_x_y" when pad_x_y is specified'
        )
    elif calculate_padding_value_method == "use_pad_x_y":
        if pad_x_y is None:
            raise ValueError(
                'pad_x_y must be provided when calculate_padding_value_method is "use_pad_x_y"'
            )
        elif (
            not isinstance(pad_x_y, list)
            or len(pad_x_y) != 2
            or not isinstance(pad_x_y[0], int)
            or not isinstance(pad_x_y[1], int)
        ):
            raise ValueError("pad_x_y must be a list of two integers")

    if calculate_padding_value_method == "next_power_of_2":

        def calculate_padded_dim(_, size):
            return _shift_bit_length(size + 1)

    elif calculate_padding_value_method == "next_fast_length":

        def calculate_padded_dim(_, size):
            return next_fast_len(size)

    elif calculate_padding_value_method == "use_pad_x_y":

        def calculate_padded_dim(dim, size):
            return size + 2 * pad_x_y[2 - dim]

    else:
        raise ValueError(
            f'Unexpected calculate_padding_value_method: "{calculate_padding_value_method}"'
        )
    pad_list = []
    for index, element in enumerate(datashape):
        if index == 0:
            pad_width = (0, 0)  # do not pad the slicing dim
        else:
            diff = calculate_padded_dim(index, element) - element
            if element % 2 == 0:
                pad_width_scalar = diff // 2
                pad_width = (pad_width_scalar, pad_width_scalar)
            else:
                # need an uneven padding for odd-number lengths
                left_pad = diff // 2
                right_pad = diff - left_pad
                pad_width = (left_pad, right_pad)

        pad_list.append(pad_width)

    return pad_list


def _pad_projections(
    data: cp.ndarray,
    calculate_padding_value_method: Literal[
        "next_power_of_2", "next_fast_length", "use_pad_x_y"
    ],
    pad_x_y: Optional[list],
) -> Tuple[cp.ndarray, Tuple[int, int]]:
    """
    Performs padding of each projection to a size optimal for FFT.
    If the shape is not even we also care of that before padding.

    Parameters
    ----------
    data : cp.ndarray
        3d projection data
    calculate_padding_value_method: str
        Method to calculate the padded size of the input data. Accepted values are 'next_power_of_2', 'next_fast_length' and 'use_pad_x_y`.
    pad_x_y: list | None:
        Padding values in pixels horizontally and vertically. Must be None, unless `calculate_padding_value_method` is 'use_pad_x_y'.


    Returns
    -------
    Tuple consisting of:
    ndarray: padded 3d projection data
    tuple: a tuple with padding dimensions
    """
    full_shape_data = cp.shape(data)

    pad_list = _calculate_pad_size(
        full_shape_data, calculate_padding_value_method, pad_x_y
    )

    padded_data = cp.pad(data, tuple(pad_list), "edge")

    return padded_data, tuple(pad_list)


def _wavelength_micron(energy: float) -> float:
    SPEED_OF_LIGHT = 299792458e2 * 10000.0  # [microns/s]
    PLANCK_CONSTANT = 6.58211928e-19  # [keV*s]
    return 2 * math.pi * PLANCK_CONSTANT * SPEED_OF_LIGHT / energy


def _reciprocal_coord(pixel_size: float, num_grid: int) -> np.ndarray:
    """
    Calculate reciprocal grid coordinates for a given pixel size
    and discretization.

    Parameters
    ----------
    pixel_size : float
        Detector pixel size in microns.
    num_grid : int
        Size of the reciprocal grid.

    Returns
    -------
    ndarray
        Grid coordinates.
    """
    n = num_grid - 1
    rc = np.arange(-n, num_grid, 2, dtype=cp.float32)
    rc *= 2 * math.pi / (n * pixel_size)
    return rc
