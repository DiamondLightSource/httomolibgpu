#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2023 Diamond Light Source Ltd.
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
# Created Date: 23 March 2023
# ---------------------------------------------------------------------------
"""Module for data type morphing functions:

* :func:`httomolibgpu.misc.morph.sino_360_to_180`

* :func:`httomolibgpu.misc.morph.data_resampler`

* :func:`httomolibgpu.misc.morph.average_projection_frames`

"""

from __future__ import annotations

from typing import Literal, Union

import numpy as np

from httomolibgpu import cupywrapper
from httomolibgpu.misc.utils import (
    __check_if_data_3D_array,
    __check_if_data_correct_type,
    __check_if_positive_nonzero,
    __check_variable_type,
)

cp = cupywrapper.cp
cupy_run = cupywrapper.cupy_run


if cupy_run:
    from cupyx.scipy.interpolate import interpn
else:
    interpn = cupywrapper._UnavailableGPU("interpn")


__all__ = [
    "sino_360_to_180",
    "data_resampler",
    "average_projection_frames",
]


def sino_360_to_180(
    data: cp.ndarray,
    overlap: Union[float, int] = 1,
    side: Literal["left", "right"] = "left",
) -> cp.ndarray:
    """
    Converts 0-360 degrees sinogram to a 0-180 sinogram.
    If the number of projections in the input data is odd, the last projection
    will be discarded. See :cite:`vo2021data`.

    Parameters
    ----------
    data : cp.ndarray
        Input 3D data.
    overlap : float or int
        Overlapping number of pixels. Floats will be converted to integers.
    side : str
        'left' if rotation center is close to the left of the
        field-of-view, 'right' otherwise.
    Returns
    -------
    cp.ndarray
        Output 3D data.
    """
    ### Data and parameters checks ###
    methods_name = "sino_360_to_180"
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32", "uint16"], methods_name=methods_name
    )
    __check_variable_type(overlap, [int, float], "overlap", [], methods_name)
    __check_variable_type(side, [str], "side", ["left", "right"], methods_name)
    ###################################
    #
    dx, dy, dz = data.shape

    overlap = int(np.round(overlap))
    if overlap % 2 != 0:
        overlap += 1
    overlap_pos = abs(overlap)
    if overlap_pos >= dz - 1:
        raise ValueError("Overlap must be less than size of the horizontal detector")
    n = dx // 2
    out = cp.empty((n, dy, 2 * dz - overlap), dtype=data.dtype)

    if side == "left":
        if overlap == 0:
            out[:, :, -dz:] = data[:n, :, :]
            out[:, :, :dz] = data[n : 2 * n, :, :][:, :, ::-1]
            return out
        elif overlap < 0:
            out[:, :, -dz:] = data[:n, :, :]
            out[:, :, : (dz + overlap_pos)] = cp.pad(
                data[n : 2 * n, :, :][:, :, ::-1],
                pad_width=(
                    (0, 0),
                    (0, 0),
                    (0, overlap_pos),
                ),
                mode="edge",
            )
            return out
        else:
            weights = cp.linspace(0, 1.0, overlap, dtype=cp.float32)
            out[:, :, -dz + overlap :] = data[:n, :, overlap:]
            out[:, :, : dz - overlap] = data[n : 2 * n, :, overlap:][:, :, ::-1]
            out[:, :, dz - overlap : dz] = (
                weights * data[:n, :, :overlap]
                + (weights * data[n : 2 * n, :, :overlap])[:, :, ::-1]
            )
    if side == "right":
        if overlap == 0:
            out[:, :, :dz] = data[:n, :, :]
            out[:, :, dz::] = data[n : 2 * n, :, :][:, :, ::-1]
            return out
        elif overlap < 0:
            out[:, :, : (dz + overlap_pos)] = cp.pad(
                data[:n, :, :],
                pad_width=(
                    (0, 0),
                    (0, 0),
                    (0, overlap_pos),
                ),
                mode="edge",
            )
            out[:, :, (dz + overlap_pos) : :] = data[n : 2 * n, :, :][:, :, ::-1]
            return out
        else:
            weights = cp.linspace(1.0, 0, overlap, dtype=cp.float32)
            out[:, :, : dz - overlap] = data[:n, :, :-overlap]
            out[:, :, -dz + overlap :] = data[n : 2 * n, :, :-overlap][:, :, ::-1]
            out[:, :, dz - overlap : dz] = (
                weights * data[:n, :, -overlap:]
                + (weights * data[n : 2 * n, :, -overlap:])[:, :, ::-1]
            )

    return cp.pad(
        out,
        pad_width=(
            (0, 0),
            (0, 0),
            (overlap_pos // 2, overlap_pos // 2),
        ),
        mode="edge",
    )


def data_resampler(
    data: cp.ndarray,
    newshape: list,
    axis: int = 1,
    interpolation: Literal[
        "linear", "nearest", "slinear", "cubic", "quintic", "pchip"
    ] = "linear",
) -> cp.ndarray:
    """
    Down/Up-resampler of the input data implemented through interpn function.
    Please note that the method will leave the specified axis
    dimension unchanged, e.g. (128,128,128) -> (128,256,256) for axis = 0 and
    newshape = [256,256].

    Parameters
    ----------
    data : cp.ndarray
        3d cupy array.
    newshape : list
        Two positive integer sizes for the resampled axes, in input axis order.
        The first and last output samples align with the input endpoints.
        A size of one selects the first input sample on that axis.
    axis : int, optional
        Axis along which the scaling is applied. Defaults to 1.
    interpolation : str, optional
        Selection of interpolation method. Defaults to 'linear'. Supported "linear",
        "nearest", "slinear", "cubic", "quintic" and "pchip".

    Raises
    ------
    ValueError
        If data is not 3D.

    Returns
    -------
    cp.ndarray
        Resampled 3D array, with the selected axis length unchanged.
    """
    cupywrapper.require_gpu("data_resampler")

    ### Data and parameters checks ###
    methods_name = "data_resampler"
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32", "uint16"], methods_name=methods_name
    )
    __check_variable_type(newshape, [list], "newshape", [], methods_name)
    if len(newshape) != 2 or any(
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, (int, np.integer))
        or size <= 0
        for size in newshape
    ):
        raise ValueError("newshape must contain two positive integer sizes")
    __check_variable_type(axis, [int], "axis", [0, 1, 2], methods_name)
    __check_variable_type(
        interpolation,
        [str],
        "interpolation",
        ["linear", "nearest", "slinear", "cubic", "quintic", "pchip"],
        methods_name,
    )
    ###################################
    #
    expanded = False
    # if 2d data is given it is extended into a 3D array along the vertical dimension
    if data.ndim == 2:
        expanded = True
        data = cp.expand_dims(data, 1)
        axis = 1

    N, M, Z = cp.shape(data)

    if axis == 0:
        xaxis = cp.arange(M, dtype=cp.float32)
        yaxis = cp.arange(Z, dtype=cp.float32)
        scaled_data = cp.empty((N, newshape[0], newshape[1]), dtype=cp.float32)
    if axis == 1:
        xaxis = cp.arange(N, dtype=cp.float32)
        yaxis = cp.arange(Z, dtype=cp.float32)
        scaled_data = cp.empty((newshape[0], M, newshape[1]), dtype=cp.float32)
    if axis == 2:
        xaxis = cp.arange(N, dtype=cp.float32)
        yaxis = cp.arange(M, dtype=cp.float32)
        scaled_data = cp.empty((newshape[0], newshape[1], Z), dtype=cp.float32)

    points = (xaxis, yaxis)

    y1 = np.linspace(0, len(xaxis) - 1, num=newshape[0], dtype=np.float32)
    x1 = np.linspace(0, len(yaxis) - 1, num=newshape[1], dtype=np.float32)

    xi_mesh = np.meshgrid(x1, y1)
    xi = np.empty((2, newshape[0], newshape[1]), dtype=np.float32)
    xi[0, :, :] = xi_mesh[1]
    xi[1, :, :] = xi_mesh[0]
    xi_size = xi.size
    xi = np.rollaxis(xi, 0, 3)
    xi = np.reshape(xi, [xi_size // 2, 2])
    xi = cp.asarray(xi, dtype=cp.float32, order="C")

    if axis == 0:
        for j in range(N):
            res = interpn(
                points,
                data[j, :, :],
                xi,
                method=interpolation,
                bounds_error=False,
                fill_value=0.0,
            )
            scaled_data[j, :, :] = cp.reshape(
                res, [newshape[0], newshape[1]], order="C"
            )
    elif axis == 1:
        for j in range(M):
            res = interpn(
                points,
                data[:, j, :],
                xi,
                method=interpolation,
                bounds_error=False,
                fill_value=0.0,
            )
            scaled_data[:, j, :] = cp.reshape(
                res, [newshape[0], newshape[1]], order="C"
            )
    else:
        for j in range(Z):
            res = interpn(
                points,
                data[:, :, j],
                xi,
                method=interpolation,
                bounds_error=False,
                fill_value=0.0,
            )
            scaled_data[:, :, j] = cp.reshape(
                res, [newshape[0], newshape[1]], order="C"
            )

    if expanded:
        scaled_data = cp.squeeze(scaled_data, axis=axis)
    return scaled_data


def average_projection_frames(
    data: cp.ndarray,
    projection_averaging_factor: int = 2,
) -> cp.ndarray:
    """
    This method averages/downsamples by averaging data along the angular direction based on the provided projection_averaging_factor.

    Parameters
    ----------
    data : cp.ndarray
        3d cupy array given as (angles, detY, detX).
    projection_averaging_factor : int
        to average every (defined by the provided factor) consecutive projections into one effective projection.

    Raises
    ------
    ValueError
        If data is not 3D.

    Returns
    -------
    cp.ndarray
        Projection stack with consecutive angular frames averaged in groups.
    """

    ### Data and parameters checks ###
    methods_name = "average_projection_frames"
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32", "uint16"], methods_name=methods_name
    )
    __check_if_positive_nonzero(
        projection_averaging_factor,
        "projection_averaging_factor",
        True,
        True,
        methods_name,
    )

    ###################################
    if projection_averaging_factor > 1:
        k = projection_averaging_factor
        n_proj = data.shape[0]

        n_full = n_proj // k
        remainder = n_proj % k

        n_out = n_full + (remainder > 0)

        averaged = cp.empty((n_out, *data.shape[1:]), dtype=data.dtype)

        if n_full:
            averaged[:n_full] = (
                data[: n_full * k].reshape(n_full, k, *data.shape[1:]).mean(axis=1)
            )

        if remainder:
            averaged[-1] = data[n_full * k :].mean(axis=0)

        return averaged
    else:
        return data
