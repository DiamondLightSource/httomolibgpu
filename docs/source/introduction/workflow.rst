Data conventions and a first reconstruction
===========================================

Start with :doc:`installation` for a compatible GPU environment. This page
explains how to pass your arrays through the standalone library; for managed
pipelines and data loading, see :doc:`httomo`.

Array layout and units
----------------------

.. list-table:: Common conventions
   :header-rows: 1
   :widths: 25 45 30

   * - Quantity
     - Layout or units
     - Details
   * - Projection stack
     - ``(angles, detector rows, detector columns)``
     - Most GPU methods accept CuPy arrays; check each function's dtype requirements.
   * - Flats and darks
     - ``(rows, columns)`` or ``(calibration frames, rows, columns)``
     - A 2D image is one calibration frame. Detector dimensions must match the projections; frame counts may differ.
   * - Reconstruction angles
     - One-dimensional NumPy array in radians
     - One angle per projection; convert degree metadata with ``numpy.deg2rad``.
   * - Rotation centre
     - Horizontal detector coordinate in pixels
     - Supply the coordinate before reconstruction padding. Update it after detector cropping or resampling.
   * - Reconstructed volume
     - ``(Y, detector row, X)``
     - A reconstructed slice is ``volume[:, row, :]``. Detector rows occupy the middle axis.
   * - Paganin parameters
     - Pixel size in micrometres, distance in metres, energy in keV
     - The input is corrected transmission, before the negative logarithm.
   * - Paganin output
     - Dimensionless attenuation projections
     - Includes the negative logarithm. Optional conversion to material thickness requires a known attenuation coefficient; see :ref:`phase_contrast_module`.

``FBP2d_astra`` takes NumPy projections and returns a NumPy volume. The 3D
reconstruction wrappers take CuPy projections and return CuPy volumes. Their
input must reside on the CUDA device selected by ``gpu_id``. Utility and
centre-finding functions have their own return types; follow the API reference.

Array backends and input changes
--------------------------------

Each method guide has an **Inputs and outputs** section stating the array type,
layout, dtype, result and whether the input can change. GPU algorithms require
CuPy arrays and an accessible CUDA device, except ``FBP2d_astra`` which accepts
NumPy projections but still reconstructs on the GPU. Projection angles are
NumPy arrays in radians.

A small set of utilities uses the shared array backend: ``minus_log``,
``average_projection_frames``, ``sino_360_to_180``,
``seam_blend_stitched_data`` and ``argsort_with_reverse``. The backend is selected
when the library is imported: CuPy when CUDA is available, NumPy otherwise.
These utilities do not choose a backend independently for each input. Use CuPy
arrays with the CUDA backend and NumPy arrays with the CPU fallback. Outputs
use that same backend. Convert explicitly with ``cupy.asarray`` or
``cupy.asnumpy`` when moving between host and device.

Some methods return new arrays; others change the supplied array. In particular,
``data_checker``, distortion correction and several stripe-removal methods can
modify inputs. Centre finding can replace NaNs and infinities while checking
its input. Pass ``data.copy()`` when the original values must be preserved.
Sliced arrays share storage with their parent, so an in-place method can change
the selected elements of that parent as well.

Choose the data domain before reconstruction
--------------------------------------------

For absorption tomography, a typical processing order is:

#. Correct raw-count zingers if needed with
   :func:`~httomolibgpu.misc.corr.remove_outlier`.
#. Convert counts to transmission with
   :func:`~httomolibgpu.prep.normalize.dark_flat_field_correction`.
#. Convert transmission to line integrals using **one** of these routes:

   * Absorption-only processing: :func:`~httomolibgpu.prep.normalize.minus_log`.
   * Single-material phase retrieval: :func:`~httomolibgpu.prep.phase.paganin_filter`,
     which already includes the negative logarithm.

#. Apply suitable stripe correction and determine the rotation centre.
#. Reconstruct with a transmission reconstruction method, then denoise or
   rescale the result when needed.

The order of geometric correction, stripe correction and phase retrieval
can depend on the acquisition. Consult the individual guides and inspect
intermediate images. Applying ``minus_log`` after ``paganin_filter`` applies
the logarithm twice. ``OSEM3d_tomobar`` is a separate emission model: supply
nonnegative emission measurements rather than transmission line integrals.

A minimal absorption reconstruction
-----------------------------------

This function accepts your already loaded raw projections, flats, darks,
angle metadata in degrees and estimated rotation centre. It uses a lower
transmission bound to keep the logarithm finite; choose that bound for your
data and inspect any values that are clipped.

.. code-block:: python

   import numpy as np
   import cupy as cp
   from httomolibgpu.prep.normalize import dark_flat_field_correction, minus_log
   from httomolibgpu.recon.algorithm import FBP3d_tomobar


   def reconstruct(raw, flats, darks, angles_degrees, center):
       transmission = dark_flat_field_correction(
           cp.asarray(raw, dtype=cp.float32),
           cp.asarray(flats, dtype=cp.float32),
           cp.asarray(darks, dtype=cp.float32),
           lower_bound=1e-6,
       )
       line_integrals = minus_log(transmission)
       angles = np.deg2rad(np.asarray(angles_degrees, dtype=np.float32))
       volume = FBP3d_tomobar(line_integrals, angles, center=center)
       return cp.asnumpy(volume)

For worked examples with datasets, processing parameters and saved outputs,
see :doc:`../validation/reconstruction/index`. For synthetic data and the
figures used in the method guides, see :doc:`../scripts/README`.
