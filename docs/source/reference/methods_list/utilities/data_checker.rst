Check data for invalid values
=============================

``data_checker``

Inspect supported arrays for NaN and infinity values, optionally correct them, and report warnings. This is useful between processing stages when diagnosing numerical problems.

Usage and parameters
--------------------

``infsnans_correct`` enables checking and correction of NaN and infinity values.
``verbosity`` controls reporting, and ``data_to_method_name`` identifies the
upstream operation. Inspect the source of invalid data rather than relying only
on replacement values.

``zeros_warning`` is currently unused; the zero-content check is disabled.

Implementation reference
------------------------

See the `library implementation <https://github.com/DiamondLightSource/httomolibgpu/blob/main/httomolibgpu/misc/utils.py>`_
for the precise numerical conventions used by this utility.

Inputs and outputs
------------------

* **Input:** A 2D image or 3D CuPy array, ``float32`` or ``uint16``.
* **Output:** The supplied array, with the same shape and dtype.
* **Input changes:** NaNs and infinities are replaced by zero in place when correction is enabled. For a view, only its selected elements are changed.

API reference
-------------

:func:`httomolibgpu.misc.utils.data_checker` — signature, input/output types and full parameter details.
