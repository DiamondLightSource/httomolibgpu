"""Load packaged CUDA kernels through the shared array backend."""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

from httomolibgpu import cupywrapper

cp = cupywrapper.cp


def load_cuda_module(
    file: str,
    name_expressions: Optional[List[str]] = None,
    options: Tuple[str, ...] = tuple(),
) -> cp.RawModule:
    """Compile a bundled CUDA source file into a CuPy module.

    Parameters
    ----------
    file : str
        Source basename without the .cu suffix, relative to this package's
        CUDA kernel directory.
    name_expressions : list of str, optional
        Kernel names or C++ template expressions to expose through the module.
        None uses CuPy's default name handling.
    options : tuple of str, optional
        Additional compiler options appended after the default C++17 flag.

    Returns
    -------
    cupy.RawModule
        Module used to retrieve kernels with get_function.

    Raises
    ------
    RuntimeError
        If CuPy or an accessible CUDA device is unavailable.
    OSError
        If the CUDA source file cannot be read.
    """
    cupywrapper.require_gpu("load_cuda_module")

    dir = os.path.dirname(os.path.abspath(__file__))
    file = os.path.join(dir, file + ".cu")
    # insert a preprocessor line directive to assist compiler errors (so line numbers show correctly in output)
    escaped = file.replace("\\", "\\\\")
    code = '#line 1 "{}"\n'.format(escaped)
    with open(file, "r") as f:
        code += f.read()

    return cp.RawModule(
        options=("-std=c++17", *options), code=code, name_expressions=name_expressions
    )
