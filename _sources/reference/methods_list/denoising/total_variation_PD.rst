.. _method_total_variation_PD:

Total Variation denoising (PD)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Description**

`Total variation (TV) denoising <https://en.wikipedia.org/wiki/Total_variation_denoising>`_ using the Chambolle–Pock primal-dual optimisation strategy :cite:`chambolle2011first` is more advanced
method compared to :ref:`method_total_variation_ROF` which uses smoothed version of the TV-norm :cite:`rudin1992nonlinear`.

From the user perspective this model usually leads to true piecewise-constant images with a better contrast.

.. list-table::


    * - .. figure:: ../../../_static/figures/FBP.png

           The noisy image

      - .. figure:: ../../../_static/figures/SB.png

           Recovery using PD-TV denoising

      - .. figure:: ../../../_static/figures/SB_zoom.png

           Zoomed to PD-TV denoised image

Mathematically speaking, the optimisation problem involving the exact TV-norm needs to be solved, where the TV norm is defined as:

.. math::

   \min_{u\in C}\;\frac{1}{2}\lVert u-f\rVert_2^2
   +\lambda\sum_p\lVert(Du)_p\rVert_2.

Here :math:`f` is the noisy input, :math:`u` is the output, :math:`D` is the
spatial finite-difference operator and :math:`\lambda` controls smoothing.
The set :math:`C` is unconstrained unless nonnegativity is requested.


Earlier primal-dual formulations introduced an auxiliary flux variable to
handle the nonsmooth TV term :cite:`chan1999nonlinear`. The current ToMoBAR
implementation uses first-order Chambolle–Pock updates rather than that earlier
Newton-type scheme.

More information about different denoising models, including TV-models can be found in this paper :cite:`kazantsev2019ccpi`.

**Where and how to use it:**

Use it when the noise in the reconstructed image/volume needs to be removed. The TV-denoising should work better than :ref:`method_median_filter` and introduce less undesirable smoothing and features distortion/disappearance. Also the contrast improvement is expected.

.. note:: Applying denoising after the reconstruction is different to employ that kind of smoothing as a regularisation within an iterative method. Use the latter when the projection data is undersampled and of poor quality (many artefacts, distortions, etc.). In that case, just denoising, might be not very effective and iterative methods like :ref:`method_FISTA3d_tomobar` should be used.

**What are the adjustable parameters:**

* :code:`regularisation_parameter` Is the most important parameter as it controls the level of smoothing of the image. Larger values lead to more smoothing, which can lead to undesirable oversmoothing.

* :code:`iterations` Algorithm iterations. You will also need a significant number of iterations for this optimisation scheme. It is recommended to keep the number of iterations between 500 and 2000 iterations.

* :code:`isotropic` Choose between the preference of the smoothing dimension of the TV norm, isotropic (True) or anisotropic (False). Defaults to isotropic.

* :code:`nonnegativity` Enables non-negativity in iterations which can lead to better contrast. Disabled by default.

* :code:`lipschitz_const` This parameter controls the stability of convergence. Defaults to 8, which should satisfy the condition.


**Validation examples and images**

See the :doc:`pepper-image comparison <../../../validation/denoising/denoising_peppers>`
and :doc:`3D Shepp–Logan comparison <../../../validation/denoising/denoising_shepp_logan_3d>`
for saved denoised images, parameter settings, PSNR and SSIM.

Papers and further reading
--------------------------

* `A first-order primal-dual algorithm for convex problems with applications to imaging <https://doi.org/10.1007/s10851-010-0251-1>`_.
* `Nonlinear total variation based noise removal algorithms <https://doi.org/10.1016/0167-2789(92)90242-F>`_.
* `A nonlinear primal-dual method for total variation-based image restoration <https://doi.org/10.1137/S1064827596299767>`_.
* `CCPi-Regularisation toolkit for computed tomographic image reconstruction with proximal splitting algorithms <https://doi.org/10.1016/j.softx.2019.04.003>`_.

Inputs and outputs
------------------

* **Input:** A ``float32`` CuPy volume ``(Z, Y, X)``. Represent a 2D image as ``(1, Y, X)`` and use the configured CUDA device.
* **Output:** A new ``float32`` CuPy volume with the input shape. Half-precision options affect internal work arrays rather than output dtype.
* **Input changes:** Input values are unchanged.

API reference
-------------

:func:`httomolibgpu.misc.denoise.total_variation_PD` — signature, input/output types and full parameter details.
