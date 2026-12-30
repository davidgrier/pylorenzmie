References
==========

The literature behind the methods of pylorenzmie.  Work on reconstruction is
listed at the end of :doc:`reconstruction`, and more on blurring at the end of
:doc:`motionblur`.

Lorenz-Mie analysis of colloidal particles
------------------------------------------

* S.-H. Lee, Y. Roichman, G.-R. Yi, S.-H. Kim, S.-M. Yang, A. van Blaaderen,
  P. van Oostrum and D. G. Grier, "Characterizing and tracking single
  colloidal particles with video holographic microscopy," *Optics Express*
  **15**, 18275-18282 (2007).
* \C. Martin, L. E. Altman, S. Rawat, A. Wang, D. G. Grier and V. N.
  Manoharan, "In-line holographic microscopy with model-based analysis,"
  *Nature Reviews Methods Primers* **2**, 83 (2022).

Motion blurring
---------------

* \L. Dixon, F. C. Cheong and D. G. Grier, "Holographic particle-streak
  velocimetry," *Optics Express* **19**, 4393-4398 (2011).
  `doi:10.1364/OE.19.004393 <https://doi.org/10.1364/OE.19.004393>`__.
  Introduces the measurement of velocity from the blurring of a single
  hologram, the basis of :doc:`motionblur`.

Holography of swimming bacteria
-------------------------------

* \A. Wang, R. F. Garmann and V. N. Manoharan, "Tracking *E. coli* runs and
  tumbles with scattering solutions and digital holographic microscopy,"
  *Optics Express* **24**, 23719-23725 (2016). Fits a scattering model of a
  spherocylinder to holograms of *E. coli*, the model of :doc:`ecolitool`, and
  finds an index of 1.36 to 1.39.
* \F. C. Cheong, C. C. Wong, Y. Gao, M. H. Nai, Y. Cui, S. Park, L. J. Kenney
  and C. T. Lim, "Rapid, high-throughput tracking of bacterial motility in 3D
  via phase-contrast holographic video microscopy," *Biophysical Journal*
  **108**, 1248-1256 (2015).
* \P. Liu, L. Chin, W. Ser, T. Ayi, P. Yap, T. Bourouina and Y. Leprince-Wang,
  "Real-time measurement of single bacterium's refractive index using
  optofluidic immersion refractometry," *Procedia Engineering* **87**, 356-359
  (2014).
* \M. A. Yurkin and A. G. Hoekstra, "The discrete-dipole-approximation code
  ADDA: capabilities and known limitations," *Journal of Quantitative
  Spectroscopy and Radiative Transfer* **112**, 2234-2247 (2011).
* \S. A. Matthews *et al.*, "Real-time 3D tracking of swimming microbes using
  digital holographic microscopy and deep learning," *PLoS ONE* **19**,
  e0301182 (2024).  A neural network detects the microbes, which makes
  tracking fast.
* \A. E. Balaev, K. N. Dvoretski and V. A. Doubrovski, "Determination of
  refractive index of rod-shaped bacteria from spectral extinction
  measurements," *Proceedings of SPIE* **5068**, 375-380 (2003).  The
  index of *E. coli* K12 is 1.397 at 589 nm, and rises toward short
  wavelengths.
* C.-W. Tai, A. Ahmadzadegan, A. Ardekani and V. Narsimhan, "A forward
  reconstruction, holographic method to overcome the lens effect during 3D
  detection of semi-transparent, non-spherical particles," *Soft Matter*
  **19**, 115-127 (2023).  Follows the motion of *E. coli* without a scattering
  model.
* \A. Wang, T. G. Dimiduk, J. Fung, S. Razavi, I. Kretzschmar, K. Chaudhary
  and V. N. Manoharan, "Using the discrete dipole approximation and
  holographic microscopy to measure rotational dynamics of non-spherical
  colloidal particles," *Journal of Quantitative Spectroscopy and Radiative
  Transfer* **146**, 499-509 (2014).  Holography of rods and Janus particles.

Lorenz-Mie theory of light scattering
-------------------------------------

* \C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by
  Small Particles* (Wiley, 1983).
* \M. I. Mishchenko, L. D. Travis and A. A. Lacis, *Scattering,
  Absorption, and Emission of Light by Small Particles* (Cambridge University
  Press, 2002).
* \G. Gouesbet and G. Gréhan, *Generalized Lorenz-Mie Theories* (Springer,
  2011).

T-matrix method (the spherocylinder of ecolitool)
-------------------------------------------------

* \P. C. Waterman, "Symmetry, unitarity, and geometry in electromagnetic
  scattering," *Physical Review D* **3**, 825-839 (1971).
* \M. I. Mishchenko, L. D. Travis and D. W. Mackowski, "T-matrix computations
  of light scattering by nonspherical particles: a review," *Journal of
  Quantitative Spectroscopy and Radiative Transfer* **55**, 535-575 (1996).
* \M. I. Mishchenko and L. D. Travis, "Capabilities and limitations of a
  current FORTRAN implementation of the T-matrix method for randomly
  oriented, rotationally symmetric scatterers," *Journal of Quantitative
  Spectroscopy and Radiative Transfer* **60**, 309-324 (1998).

Computational methods
---------------------

* \W. Yang, "Improved recursive algorithm for light scattering by a
  multilayered sphere," *Applied Optics* **42**, 1710-1720 (2003).
* \O. Pena and U. Pal, "Scattering of electromagnetic radiation by a
  multilayered sphere," *Computer Physics Communications* **180**, 2348-2354
  (2009).
* \W. J. Wiscombe, "Improved Mie scattering algorithms," *Applied Optics*
  **19**, 1505-1509 (1980).
* \A. A. R. Neves and D. Pisignano, "Effect of finite terms on the truncation
  error of Mie series," *Optics Letters* **37**, 2418-2420 (2012).
