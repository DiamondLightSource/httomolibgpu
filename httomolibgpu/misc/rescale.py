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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either ecpress or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 1 March 2024
# ---------------------------------------------------------------------------
"""Module for data rescaling. For more detailed information see :ref:`data_rescale_module` :

* :func:`httomolibgpu.misc.rescale.rescale_to_int`

"""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union
from numbers import Real

import numpy as np

from httomolibgpu import cupywrapper
from httomolibgpu.misc.utils import __check_if_data_correct_type, __check_variable_type

cp = cupywrapper.cp


__all__ = [
    "rescale_to_int",
]


def rescale_to_int(
    data: cp.ndarray,
    perc_range_min: Union[float, int] = 0.0,
    perc_range_max: Union[float, int] = 100.0,
    bits: Literal[8, 16, 32] = 8,
    glob_stats: Optional[Tuple[float, float, float, int]] = None,
) -> cp.ndarray:
    """
    Rescales the data given as float32 type and converts it into the range of an unsigned integer type
    with the given number of bits. For more detailed information and examples, see :ref:`method_rescale_to_int`.

    Parameters
    ----------
    data : cp.ndarray
        Input float32 CuPy array. NaNs and infinities are treated as zero
        before computing the intensity range and scaling. The input is unchanged.
    perc_range_min: float, int
        The lower cutoff point in the input data, in percent of the data range (defaults to 0).
        The lower bound is computed as min + perc_range_min/100*(max-min)
    perc_range_max: float, int
        The upper cutoff point in the input data, in percent of the data range (defaults to 100).
        The upper bound is computed as min + perc_range_max/100*(max-min)
    bits : {8, 16, 32}
        The number of bits in the output integer range (defaults to 8).
        Allowed values are:
        - 8 -> uint8
        - 16 -> uint16
        - 32 -> uint32
    glob_stats: tuple, optional
        Global statistics of the full dataset (beyond the data passed into this call).
        It's a tuple with (min, max, sum, num_items). If not given, the min/max is
        computed from the given data. Supply four values with finite numeric
        minimum and maximum, with minimum <= maximum.

    Returns
    -------
    cp.ndarray
        The original data, clipped to the range specified with the perc_range_min and
        perc_range_max, and scaled to the full range of the output integer type
    """
    cupywrapper.require_gpu("rescale_to_int")

    ### Data and parameters checks ###
    methods_name = "rescale_to_int"
    __check_if_data_correct_type(
        data, accepted_type=["float32"], methods_name=methods_name
    )
    __check_variable_type(
        perc_range_min, [int, float], "perc_range_min", [], methods_name
    )
    __check_variable_type(
        perc_range_max, [int, float], "perc_range_max", [], methods_name
    )
    __check_variable_type(bits, [int], "bits", [8, 16, 32], methods_name)
    __check_variable_type(
        glob_stats, [tuple, type(None)], "glob_stats", [], methods_name
    )
    ###################################
    #
    if bits == 8:
        output_dtype: Union[type[np.uint8], type[np.uint16], type[np.uint32]] = np.uint8
    elif bits == 16:
        output_dtype = np.uint16
    else:
        output_dtype = np.uint32

    # get the min and max integer values of the output type
    output_min = cp.iinfo(output_dtype).min
    output_max = cp.iinfo(output_dtype).max

    if not isinstance(glob_stats, tuple):
        # Use the same zero replacement as the scaling kernel. Only copy when
        # necessary, so finite inputs do not need a second float32 data buffer.
        stats_data = data
        if not bool(cp.isfinite(data).all()):
            stats_data = cp.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        min_value = float(cp.min(stats_data))
        max_value = float(cp.max(stats_data))
        del stats_data
    else:
        if len(glob_stats) != 4 or any(
            isinstance(bound, (bool, np.bool_))
            or not isinstance(bound, Real)
            or not np.isfinite(bound)
            for bound in glob_stats[:2]
        ):
            raise ValueError(
                "glob_stats must contain four values with finite numeric min/max bounds"
            )
        min_value = float(glob_stats[0])
        max_value = float(glob_stats[1])
        if min_value > max_value:
            raise ValueError("glob_stats minimum must not exceed its maximum")

    range_intensity = max_value - min_value
    input_min = (perc_range_min * (range_intensity) / 100) + min_value
    input_max = (perc_range_max * (range_intensity) / 100) + min_value

    factor = cp.float32(1.0)
    if (input_max - input_min) != 0.0:
        factor = cp.float32((output_max - output_min) / (input_max - input_min))

    res = cp.empty(data.shape, dtype=output_dtype)
    rescale_kernel = cp.ElementwiseKernel(
        "T x, raw T input_min, raw T input_max, raw T factor",
        "O out",
        """
        T x_clean = isnan(x) || isinf(x) ? T(0) : x;
        T x_clipped = x_clean < input_min ? input_min : (x_clean > input_max ? input_max : x_clean);
        T x_rebased = x_clipped - input_min;
        out = O(x_rebased * factor);
        """,
        "rescale_to_int",
    )
    rescale_kernel(data, input_min, input_max, factor, res)
    return res
