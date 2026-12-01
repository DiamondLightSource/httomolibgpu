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
# Created Date: 21/October/2022
# ---------------------------------------------------------------------------
"""Module for data correction. For more detailed information see :ref:`data_correction_module`.

* :func:`httomolibgpu.misc.corr.median_filter`

* :func:`httomolibgpu.misc.corr.remove_outlier`

"""

from __future__ import annotations

from typing import Union

from httomolibgpu import cupywrapper
from httomolibgpu.cuda_kernels import load_cuda_module
from httomolibgpu.misc.utils import (
    __check_if_data_3D_array,
    __check_if_data_correct_type,
    __check_if_positive_nonzero,
    __check_variable_type,
)

cp = cupywrapper.cp


__all__ = [
    "median_filter",
    "remove_outlier",
]


def median_filter(
    data: cp.ndarray,
    kernel_size: int = 3,
    dif: Union[float, int] = 0.0,
) -> cp.ndarray:
    """
    Applies 3D median filter to a 3D CuPy array. For more detailed information, see :ref:`method_median_filter`.

    Parameters
    ----------
    data : cp.ndarray
        Input CuPy 3D array either float32 or uint16 data type.
        Sliced and transposed arrays are supported; the input is not modified.
    kernel_size : int
        The size of the filter's kernel (a "diameter").
    dif : float, int
        Expected difference value between outlier value and the
        median value of the array, leave equal to 0 for classical median.

    Returns
    -------
    cp.ndarray
        Median filtered 3D CuPy array either float32 or uint16 data type.

    Raises
    ------
    ValueError
        If the input array is not three dimensional.
    """
    cupywrapper.require_gpu("median_filter")
    ### Data and parameters checks ###
    methods_name = "median_filter/remove_outlier"
    __check_if_data_3D_array(data, methods_name)
    __check_if_data_correct_type(
        data, accepted_type=["float32", "uint16"], methods_name=methods_name
    )
    __check_variable_type(
        kernel_size, [int], "kernel_size", [3, 5, 7, 9, 11, 13], methods_name
    )
    __check_variable_type(dif, [int, float], "dif", [], methods_name)
    ###################################

    dz, dy, dx = data.shape
    input_type = data.dtype
    # Raw CUDA kernels index contiguous storage rather than array strides.
    data = cp.ascontiguousarray(data)
    output = cp.copy(data, order="C")

    # 3d median or dezinger
    kernel_name = "median_general_kernel3d_{0}_{1}".format(
        "float" if input_type == "float32" else "unsigned_short", kernel_size
    )
    block_x = 128
    # setting grid/block parameters
    block_dims = (block_x, 1, 1)
    grid_x = (dx + block_x - 1) // block_x
    grid_y = dy
    grid_z = dz
    grid_dims = (grid_x, grid_y, grid_z)
    params = (data, output, cp.float32(dif), dz, dy, dx)

    median_module = load_cuda_module("median_kernel")
    median_filt = median_module.get_function(kernel_name)

    median_filt(grid_dims, block_dims, params)

    return output


def remove_outlier(
    data: cp.ndarray, kernel_size: int = 3, dif: Union[float, int] = 1000
) -> cp.ndarray:
    """Selectively applies 3D median filter to a 3D CuPy array to remove outliers. Also called a dezinger.
    For more detailed information, see :ref:`method_outlier_removal`.

    Parameters
    ----------
    data : cp.ndarray
        Input CuPy 3D array either float32 or uint16 data type.
    kernel_size : int
        The size of the filter's kernel (a "diameter").
    dif : float, int
        Expected difference value between the outlier value (central voxel) and the
        median value of the neighbourhood. Lower values lead to median filtering.

    Returns
    -------
    cp.ndarray
        Dezingered filtered 3D CuPy array either float32 or uint16 data type.

    Raises
    ------
    ValueError
        Threshold value (dif) must be positive and nonzero.
    """
    ### Data and parameters checks ###
    __check_if_positive_nonzero(
        dif, "dif", positive=True, nonzero=True, methods_name="remove_outlier"
    )
    ###################################
    return median_filter(data, kernel_size, dif)
