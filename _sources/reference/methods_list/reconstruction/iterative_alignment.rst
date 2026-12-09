.. _method_iterative_alignment:

Iterative projection alignment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`httomolibgpu.recon.algorithm.iterative_alignment` alternates reconstruction,
reprojection and translation registration using ToMoBAR's ASTRA backend.
Iterative reprojection alignment is described by :cite:`gursoy2017rapid`.
This implementation updates detector geometry while retaining the original
measured projections.
The centre of rotation is fixed; alignment estimates per-view horizontal and
vertical translations, not rotations or deformations.

Pass projections in ``(angles, detector rows, detector columns)`` order and
angles in radians. At least three detector rows and columns are required.
For transmission tomography, apply dark/flat correction and the negative
logarithm first. OSEM instead expects nonnegative emission measurements.

.. code-block:: python

    import numpy as np
    import cupy as cp
    from httomolibgpu import iterative_alignment
    from tomobar.options import Regularisation

    # data: preprocessed CuPy projections; angles: NumPy radians.
    volume, shifts = iterative_alignment(
        data,
        angles,
        center=127.5,
        reconstruction_method="FISTA",
        subsets_number=1,
        alignment_cycles=20,
        reconstruction_iterations=2,
        solver_options={
            "nonnegativity": True,
            "regularisation": Regularisation(method="PD_TV", strength=1e-4),
        },
        max_shift=2.0,
    )
    # volume: C-contiguous float32 (Y, detector row, X).
    # shifts: NumPy (views, 2), horizontal then vertical pixels.
    np.save("detector_shifts.npy", shifts)
    cp.save("aligned_reconstruction.npy", volume)

GPU phase correlation is the default; ``registration_backend="skimage"`` selects
CPU registration with per-view transfers. Inner solvers and regularisation use
native ToMoBAR options and objective scaling. Alignment ``relaxation`` damps
shift updates; ADMM's separate relaxation belongs in ``solver_options``.

Use ``reconstruction_method="FBP3d_tomobar"`` (alias ``"FBP"``) for direct
3D filtered backprojection within the alignment loop. Set ``subsets_number=1``
and ``reconstruction_iterations=1``; ``final_reconstruction_iterations`` must
be None or 1. Each cycle reconstructs once, followed by one final reconstruction
after the last geometry update. FBP does not accept ``initial``, regularisation,
weights or iterative solver controls. For example:

.. code-block:: python

    volume, shifts = iterative_alignment(
        data,
        angles,
        reconstruction_method="FBP3d_tomobar",
        solver_options={"filter_type": "SINC", "cutoff_freq": 0.35},
        alignment_cycles=20,
    )

The FBP options use native ToMoBAR names: ``filter_type``, ``cutoff_freq``,
``clear_gpu_cache`` and ``nonnegativity``. Cache clearing and nonnegativity
are True by default. The standalone wrapper's ``filter_freq_cutoff`` corresponds
to ``cutoff_freq`` here. Masking and cropping apply to the returned volume;
registration uses full-grid reconstructions.

Offsets have the opposite sign to measured image motion. ``detector_shifts``
can supply an initial offset array, including offsets from a previous run.
``initial`` accepts a NumPy or CuPy volume in the same order as the returned volume.
The mean translation is preserved unless ``reference_view`` fixes a view.
By default the function returns the two arrays ``(volume, shifts)``. Request
histories and the final geometry with ``return_diagnostics=True``:

.. code-block:: python

    volume, shifts, diagnostics = iterative_alignment(
        data,
        angles,
        return_diagnostics=True,
    )
    print(diagnostics["converged"])
    print(diagnostics["residuals"])

The additional dictionary contains the following diagnostics. Here ``cycles``
is the number of completed alignment cycles; array-valued diagnostics use NumPy.

.. list-table:: Alignment diagnostics
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Shape and meaning
   * - ``shift_history``
     - ``(cycles + 1, views, 2)`` absolute offsets in horizontal/vertical pixels,
       including the starting geometry; the final entry equals ``shifts``.
   * - ``convergence``
     - ``(cycles,)`` RMS applied shift update in pixels.
   * - ``estimated_convergence``
     - ``(cycles,)`` RMS reference-fixed correction before damping/limiting,
       in detector pixels; this history is used for stopping.
   * - ``residuals``
     - ``(cycles + 1,)`` relative L2 projection errors before each registration
       and after the final reconstruction.
   * - ``valid_views``
     - ``(cycles, views)`` boolean usable-registration flags.
   * - ``converged``
     - True after consecutive small estimated corrections and stable residuals,
       with all views usable and final-reconstruction verification passed.
   * - ``geometry``
     - Final ToMoBAR ``Parallel3DGeometry``, including CoR and detector shifts;
       angles follow the wrapper's negated-angle convention.

Use ``registration_sigma=1.0`` for fixed Gaussian smoothing of both registration
images, or a schedule such as ``registration_sigma=[2.0] * 5 + [1.0] * 5 + [0.0]``
for coarse-to-fine filtering. Widths are in detector pixels; the last entry is held
for subsequent cycles, and the sequence length must not exceed ``alignment_cycles``.
The default 0 disables filtering. Filtering precedes centring/tapering and affects
registration only, with both CPU and GPU backends; measured reconstruction data
are unchanged. Low-pass projection matching is discussed by
`Sanders (2018) <https://arxiv.org/abs/1803.04495>`_.

Stopping uses reference-fixed estimated corrections before relaxation or limiting,
so reducing the applied step cannot manufacture convergence. All views must be
usable, the final scheduled width must have been reached, and the estimated RMS
correction must be at most ``tolerance`` for ``convergence_patience`` consecutive
stable cycles (default 3). Residual stability requires
``abs(new - old) <= residual_tolerance * max(abs(old), 1e-12)``
(default ``residual_tolerance=1e-3``). The first cycle cannot establish stability;
a failing cycle resets the count. Verification after the final reconstruction
can revoke convergence. A small correction does not guarantee absolute accuracy. Resources are
closed before return; no live ToMoBAR solver state is retained.

``solver_options`` supplies native inner-solver controls, with nonnegativity
True by default. Supply regularisation as
``solver_options={"regularisation": Regularisation(...)}``, using a native
``tomobar.options.Regularisation`` object or a dictionary of its fields
(for example, in an HTTomo YAML pipeline). Keep ``initial``, ``input_axes``, ``iterations`` and
``recon_mask_radius`` out of this dictionary; the wrapper sets them through its
dedicated controls. Weights follow the input projection axis order. Fidelity
and diagnostics options accept native ``tomobar.options.DataFidelity`` and
``Diagnostics`` objects. See the function API for all alignment controls.

Papers and further reading
--------------------------

* `Rapid alignment of nanotomography data using joint iterative reconstruction and reprojection <https://doi.org/10.1038/s41598-017-12141-9>`_.

Validation coverage
-------------------

The :download:`automated validation tests <../../../../../tests/test_recon/test_iterative_alignment.py>`
cover alignment options, diagnostics and recovery of synthetic detector translations on the GPU.
Run them from a compatible source checkout with a CUDA device; the downloaded
file is test-suite source, not a standalone notebook.

There is currently no saved validation notebook for this method. Browse the
:doc:`reconstruction validation collection <../../../validation/reconstruction/index>`
for the available notebook-based examples.

Inputs and outputs
------------------

* **Input:** Finite CuPy projections in 3D ``(angles, detector rows, detector columns)``, ``float32`` or ``uint16``, and one-dimensional NumPy angles in radians. Optional initial volumes may be NumPy or CuPy.
* **Output:** A new C-contiguous ``float32`` CuPy volume ``(Y, detector row, X)`` and NumPy shifts ``(views, 2)``. Diagnostics are returned as a third item when requested.
* **Input changes:** Input projections and supplied initial arrays are unchanged.

API reference
-------------

:func:`httomolibgpu.recon.algorithm.iterative_alignment` — signature, input/output types and full parameter details.


Detector padding and reconstruction size
----------------------------------------

Detector padding enlarges the working reconstruction grid to at least the
padded detector width. The returned image is centrally cropped to
``recon_size``, defaulting to the original detector width. A supplied initial
image uses this requested output size and is embedded in the working grid
with zero padding. Registration uses the full working grid; masking precedes
the final output crop.

HTTomo YAML regularisation
--------------------------

Use a nested mapping instead of a Python constructor; the wrapper converts it
to a ``Regularisation`` object. For example::

    - module_path: httomolibgpu.recon.algorithm
      method: iterative_alignment
      parameters:
        reconstruction_method: FISTA
        alignment_cycles: 20
        reconstruction_iterations: 2
        solver_options:
          nonnegativity: false
          regularisation:
            method: SB_TV
            strength: 0.0001
            iterations: 50
            tv_type: 0
            half_precision: false
