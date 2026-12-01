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
# Created Date: 02/June/2025
# ---------------------------------------------------------------------------
"""Various utilities for data inspection and correction"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Optional

import numpy as np

from httomolibgpu import cupywrapper
from httomolibgpu.cuda_kernels import load_cuda_module

cp = cupywrapper.cp


__all__ = [
    "data_checker",
]


def data_checker(
    data: cp.ndarray,
    infsnans_correct: bool = True,
    zeros_warning: bool = False,
    data_to_method_name: Optional[str] = None,
    verbosity: bool = True,
) -> cp.ndarray:
    """Function that performs checks on input data to ensure its validity, performs corrections and prints the warnings.
    Currently it checks for the presence of Infs and NaNs in the data and corrects them.

    Parameters
    ----------
    data : cp.ndarray
        CuPy array either float32 or uint16 data type.
    infsnans_correct: bool
        Perform correction of NaNs and Infs if they are present in the data.
    zeros_warning: bool
        Currently unused; the zero-content check is disabled.
    verbosity : bool
        Print the warnings.
    data_to_method_name : str, optional
        Method's name the output of which is tested. This is tailored for printing purposes when the method runs in HTTomo.

    Returns
    -------
    cp.ndarray
        Returns the supplied CuPy array, corrected in place. Sliced and
        transposed views modify only their selected elements.
    """
    if data.dtype not in ["uint16", "float32"]:
        raise ValueError(
            "The input data of `uint16` and `float32` data types is accepted only."
        )

    if infsnans_correct:
        data = __naninfs_check(
            data, verbosity=verbosity, method_name=data_to_method_name
        )
    # TODO
    # if zeros_warning:
    # __zeros_check(data, verbosity=verbosity, percentage_threshold = 50, method_name=data_to_method_name)

    return data


def __naninfs_check(
    data: cp.ndarray,
    verbosity: bool = True,
    method_name: Optional[str] = None,
) -> cp.ndarray:
    """
    This function finds NaN's, +-Inf's in the input data and then prints the warnings and correct the data if correction is enabled.

    Parameters
    ----------
    data : cp.ndarray
        Input CuPy or Numpy array either float32 or uint16 data type.
    verbosity : bool
        If enabled, then the printing of the warning happens when data contains infs or nans
    method_name : str, optional.
        Method's name for which the output data is tested.

    Returns
    -------
    ndarray
        Uncorrected or corrected (nans and infs converted to zeros) input array.
    """
    present_nans_infs_b = False

    input_type = data.dtype
    if len(data.shape) == 2:
        dy, dx = data.shape
        dz = 1
    else:
        dz, dy, dx = data.shape

    # Match the CUDA int* flag and use contiguous storage for the raw kernel.
    present_nans_infs = cp.zeros(1, dtype=cp.int32)
    working_data = cp.ascontiguousarray(data)

    block_x = 128
    # setting grid/block parameters
    block_dims = (block_x, 1, 1)
    grid_x = (dx + block_x - 1) // block_x
    grid_y = dy
    grid_z = dz
    grid_dims = (grid_x, grid_y, grid_z)
    params = (working_data, dz, dy, dx, present_nans_infs)

    kernel_name = "remove_nan_inf_{0}".format(
        "float" if input_type == "float32" else "unsigned_short"
    )

    module = load_cuda_module("remove_nan_inf")
    remove_nan_inf_kernel = module.get_function(kernel_name)
    remove_nan_inf_kernel(grid_dims, block_dims, params)

    if working_data is not data:
        data[...] = working_data

    if present_nans_infs[0].get() == 1:
        present_nans_infs_b = True

    if present_nans_infs_b:
        if verbosity:
            print(
                "Warning! Output data of the \033[31m{}\033[0m method contains Inf's or/and NaN's. Corrected to zeros.".format(
                    method_name
                )
            )
    return data


def __check_variable_type(
    variable,
    expected_datatype: list,
    variable_name: str,
    literals: list,
    methods_name: str,
    type_error: type[Exception] = ValueError,
):
    # Do not mutate a caller's list when adding NumPy scalar types.
    expected_datatype = list(expected_datatype)
    datatype_int_extended = [np.int8, np.int16, np.int32, np.int64]
    datatype_float_extended = [np.float16, np.float32, np.float64]
    if int in expected_datatype:
        expected_datatype.extend(datatype_int_extended)
    if float in expected_datatype:
        expected_datatype.extend(datatype_float_extended)

    abstract_numeric_type = any(
        datatype in (Integral, Real) and isinstance(variable, datatype)
        for datatype in expected_datatype
    ) and not isinstance(variable, (bool, np.bool_))
    if type(variable) not in expected_datatype and not abstract_numeric_type:
        # compare variable types and raise error
        err_str = f"Variable '{variable_name}' of '{methods_name}' method given as '{variable}' (type '{type(variable)}') must have a type {expected_datatype}."
        raise type_error(err_str)
    if literals and variable is not None:
        # check if variable should be a literal
        if variable not in literals:
            err_str = f"Variable '{variable_name}' of '{methods_name}' method given as '{variable}' must be provided as {literals}."
            raise ValueError(err_str)


def __check_if_data_ndim(data, accepted_ndim: tuple, methods_name: str):
    """Check supported dimensionalities and reject empty arrays."""
    if data.ndim not in accepted_ndim or 0 in data.shape:
        dimensions = " or ".join(f"{ndim}D" for ndim in accepted_ndim)
        raise ValueError(
            f"The input data for method '{methods_name}' must be a non-empty "
            f"{dimensions} array."
        )


def __check_if_data_3D_array(data, methods_name: str):
    __check_if_data_ndim(data, (3,), methods_name)


def __check_if_data_correct_type(data, accepted_type: list, methods_name: str):
    if data.dtype not in accepted_type:
        err_str = f"The input data type of method '{methods_name}' must be of {accepted_type}."
        raise ValueError(err_str)


def __check_if_positive_nonzero(
    variable, variable_name: str, positive: bool, nonzero: bool, methods_name: str
):
    if positive and variable < 0:
        err_str = f"Variable '{variable_name}' of '{methods_name}' must be positive."
        raise ValueError(err_str)
    if nonzero and variable == 0:
        err_str = f"Variable '{variable_name}' of '{methods_name}' must be nonzero."
        raise ValueError(err_str)
