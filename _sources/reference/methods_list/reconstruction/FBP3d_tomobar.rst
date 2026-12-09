.. _method_FBP3d_tomobar:

FBP3D (ToMoBAR)
^^^^^^^^^^^^^^^

**Description**

Filtered Back-Projection (FBP) method is implemented in `ToMoBAR <https://dkazanc.github.io/ToMoBAR>`_ software :cite:`kazantsev2020tomographic` and exposed in HTTomolibGPU. The method
consists of two parts, filtration of the projection data in Fourier space using a custom built SINC filter and then back-projecting the filtered data using `ASTRA-Toolbox <https://astra-toolbox.com>`_. The
filtering part is implemented using CuPy API and back-projection is a ray tracing operation on the GPU using ASTRA :cite:`van2016fast`. Notably the filtered data is passed to the back-projection routine directly, i.e.,
bypassing the device-host transfer, which makes this method more efficient on the GPUs, compared to :ref:`method_FBP2d_astra`.

**Where and how to use it:**

Together with :ref:`method_LPRec3d_tomobar`, this can be a first choice reconstruction method in the library. It is also fast and in well-sampled data situations delivers a similar reconstruction quality as the Log-Polar
reconstruction method. It is also recommended to use the FBP method when the data is not well and/or unevenly sampled. Note that for that type of data it might be better to use iterative algorithms instead, such as :ref:`method_CGLS3d_tomobar` or more advanced :ref:`method_FISTA3d_tomobar`.


**What are the adjustable parameters:**

Most of parameters are self-explanatory from the method's API :func:`httomolibgpu.recon.algorithm.FBP3d_tomobar`, so we will mention only the ones that potentially need more explanation.

* :code:`detector_pad` This parameter is responsible for padding of both (left/right) sides of the horizontal detector of each radiograph. This type of padding extends the edge assuming the sample outside the field of view is approximately similar. This should be used in cases when the sample is larger than the field of view or when the halo-type artifacts should be minimised. Set it to :code:`True` to enable automatic padding to avoid artifacts (middle image below).

* :code:`recon_mask_radius` This applies the circular mask to the reconstructed volume by zeroing all data outside a certain radius (right image below).

.. list-table::


    * - .. figure:: ../../../_static/figures/reconstructions/fbp3d_recon_no_pad.jpg
           :width: 200px

           FBP3d reconstruction with :code:`detector_pad=0`. Note the artifacts in the corners of the image.

      - .. figure:: ../../../_static/figures/reconstructions/fbp3d_recon_pad.jpg
           :width: 200px

           Detector padding enabled :code:`detector_pad=True`. The artifacts were removed.

      - .. figure:: ../../../_static/figures/reconstructions/fbp3d_recon_pad_mask.jpg
           :width: 200px

           Applying circular masking :code:`recon_mask_radius=0.9`.


* :code:`filter_freq_cutoff` is a positive SINC filter shape parameter in this
  wrapper, rather than a normalised cutoff shared with every other filter.
  It changes the resolution/noise balance and intensity scale. The images
  below illustrate particular settings; the current API default is 0.35.

.. list-table::


    * - .. figure:: ../../../_static/figures/reconstructions/FBP3D_tomobar_filter03.png
           :width: 315px

           FBP reconstruction with :code:`filter_freq_cutoff = 0.3` (illustrated setting; the current default is 0.35).

      - .. figure:: ../../../_static/figures/reconstructions/FBP3D_tomobar_filter20.png
           :width: 315px

           FBP reconstruction with :code:`filter_freq_cutoff = 2.0`. A slight loss of the resolution, yet reduced noise.

Papers and further reading
--------------------------

* `Fast and flexible X-ray tomography using the ASTRA toolbox <https://doi.org/10.1364/OE.24.025129>`_.

Validation examples and images
------------------------------

See the saved reconstruction images, processing settings and dataset details
in the following validation notebooks:

* :doc:`FBP3D · I12 dataset 1 <../../../validation/reconstruction/direct/fbp3d_i12_dataset1>`
* :doc:`FBP3D · I12 dataset 5 <../../../validation/reconstruction/direct/fbp3d_i12_dataset5>`
* :doc:`FBP3D · I13 dataset 3 <../../../validation/reconstruction/direct/fbp3d_i13_dataset3>`



Inputs and outputs
------------------

* **Input:** CuPy projections in 3D ``(angles, detector rows, detector columns)``, ``float32`` or ``uint16``, plus a one-dimensional NumPy angle array in radians. All reconstruction methods require CUDA, including the NumPy-input FBP2D wrapper.
* **Output:** A new C-contiguous ``float32`` CuPy volume in ``(Y, detector row, X)`` order. Output width and height follow ``recon_size`` and the method-specific sizing rules.
* **Input changes:** The wrappers return a separate volume without in-place preprocessing of the supplied projections.

Memory behaviour
----------------

The wrapper releases cached FFT plans and unused CuPy pool blocks during
filtering and before backprojection, leaving space for ASTRA's native projection
texture. Repeated calls may repeat FFT setup. ASTRA allocation failures propagate
as exceptions through the checked ToMoBAR projector path.

API reference
-------------

:func:`httomolibgpu.recon.algorithm.FBP3d_tomobar` — signature, input/output types and full parameter details.
