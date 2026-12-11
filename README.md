<table>
  <tr>
    <td valign="top">

# SUBMARINE

**SUBMARINE** is an open-source, topology-preserving geometric deep learning framework for joint macro- and microstructural surface-based analysis of the transient fetal subplate *in vivo*. 

Starting from a fetal $T_2$-weighted MRI and gestational age (GA), SUBMARINE deforms a subject-specific white matter (WM) surface inward—regularised by Lagrangian kinetic energy and scale-invariant face-shear losses—to reconstruct explicit, vertex-correspondent inner subplate surfaces without test-time tissue segmentations. Paired with aligned diffusion MRI, the framework enables laminar sampling and quantitative mapping of subplate thickness and diffusion microstructure across cortical folding.

</td>
    <td width="240" valign="middle" align="center">
      <img src="images/logo.png" alt="SUBMARINE Logo" width="220"/>
    </td>
  </tr>
</table>

<p align="center">
  <img src="images/overview.png" alt="SUBMARINE Overview" width="850"/>
</p>
<p align="center">
  <em><b>Overview of SUBMARINE:</b> (A) Inward deformation of a frozen SuD-CoTAN white matter surface to reconstruct the inner subplate boundary; (B) Reconstructed surfaces and projected subplate mean diffusivity across 21–35 weeks GA; (C–D) Biomechanically inspired shear and Lagrangian kinetic energy trajectory regularisers.</em>
</p>

## Key Features

* **Topology-Preserving Subplate Reconstruction:** Reconstructs explicit, vertex-correspondent WM and inner subplate surfaces across subjects and gestational ages without test-time tissue segmentations.
* **Trajectory Regularisation:** Suppresses tangential mesh distortion via a scale-invariant face-shear loss while enforcing direct, constant-speed inward vertex paths via a Lagrangian kinetic energy loss.
* **Laminar dMRI Mapping:** Projects diffusion MRI metrics (such as Mean Diffusivity) onto reconstructed surfaces to quantify subplate maturation across cortical folds.

## Related Repositories

This work builds directly on our white matter and pial surface reconstruction framework introduced at MIDL 2026:
* **SuD-CoTAN**: [https://github.com/irinagrigorescu/SuDCoTAN](https://github.com/irinagrigorescu/SuDCoTAN)

For code on how to register your data to the template, please refer to:
* **FetalSeg-CoTAN**: [github.com/irinagrigorescu/FetalSeg-CoTAN](https://github.com/irinagrigorescu/FetalSeg-CoTAN/blob/main/preprocessing/preprocessing_helpers/register_subject.py)

## Author

**Irina Grigorescu** ([GitHub](https://github.com/irinagrigorescu)) — Department of Early Life Imaging, King's College London

