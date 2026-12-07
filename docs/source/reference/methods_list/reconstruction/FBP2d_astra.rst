.. _method_FBP2d_astra:

FBP2D (ASTRA-Toolbox)
^^^^^^^^^^^^^^^^^^^^^

**Description**

This module performs Filtered-Back-projection direct reconstruction using `ASTRA-Toolbox <https://astra-toolbox.com>`_. It is an implementation of parallel-beam
`FBP_CUDA <https://astra-toolbox.com/docs/algs/FBP_CUDA.html>`_ reconstruction method by ASTRA.

.. note:: This wrapper reconstructs slices individually and transfers NumPy
   data to the GPU. The 3D wrappers avoid this slice-wise transfer pattern;
   compare their runtime and workspace requirements for your dataset.

**Where and how to use it:**

This reconstruction method can be used as a back-up option if other reconstruction algorithms do not work for some reason (e.g., GPU memory errors). As a 2D/slice-by-slice method, it has the lowest
GPU memory footprint and therefore a good choice on systems with very limited GPU memory available.

**What are the adjustable parameters:**

See :func:`httomolibgpu.recon.algorithm.FBP2d_astra` for the parameters
accepted by this wrapper. The filter options are described in ASTRA's
`FBP_CUDA documentation <https://astra-toolbox.com/docs/algs/FBP_CUDA.html>`_.

Validation examples and images
------------------------------

See the saved reconstruction images, processing settings and dataset details
in the following validation notebooks:

* :doc:`FBP2D · I12 dataset 1 <../../../validation/reconstruction/direct/fbp2d_i12_dataset1>`

Inputs and outputs
------------------

* **Input:** NumPy projections in 3D ``(angles, detector rows, detector columns)``, ``float32`` or ``uint16``, plus a one-dimensional NumPy angle array in radians. All reconstruction methods require CUDA, including the NumPy-input FBP2D wrapper.
* **Output:** A new C-contiguous ``float32`` NumPy volume in ``(Y, detector row, X)`` order. Output width and height follow ``recon_size`` and the method-specific sizing rules.
* **Input changes:** The wrappers return a separate volume without in-place preprocessing of the supplied projections.

API reference
-------------

:func:`httomolibgpu.recon.algorithm.FBP2d_astra` — signature, input/output types and full parameter details.
