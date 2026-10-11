# FireSpec: Hyperspectral Burn Mapping and Spectral Water Indices with Tanager-1

**Technical Memo — Planet Tanager Open Data Competition**
**Author:** gpriceless · **Repository:** github.com/gpriceless/tanager_wildfire (MIT License)
**Study area:** Palisades (ignited January 7, 2025) and Hughes (ignited January 22, 2025) Fires, Los Angeles, CA

---

## Abstract

FireSpec is an open-source Python toolkit that turns Tanager-1's 426-band, 30 m hyperspectral
imagery into wildfire products for the 2025 LA fires. We map sub-pixel char fraction with
Multiple Endmember Spectral Mixture Analysis (MESMA) against a USGS spectral library built with
no image content, and test it against references outside the imagery. Against the official
Palisades perimeter, char fraction has a median of 0.389 inside and 0.000 outside every mapped
perimeter (AUC 0.795); dNBR over the same fire gives 0.588 inside and 0.060 outside (AUC 0.970).
Char fraction complements dNBR rather than replacing it: dNBR separates the burn better, while
char fraction says what the burned surface is made of. Against the CAL FIRE DINS structure-damage
survey, char fraction does not separate destroyed from undamaged structures (AUC 0.530, near
chance) and dNBR does modestly (AUC 0.721): a 30 m pixel is wider than a house. We also compute
relative canopy water-content indices from resolved 970/1200/1700/2100 nm absorption features.
These are not a calibrated live fuel moisture (LFMC) product: no colocated, contemporaneous
field LFMC exists for these scenes, so none is shipped. A spectral-degradation experiment shows
that the extra bands do not improve char-fraction burn extent (perimeter AUC 0.807 from
Sentinel-2's 10 simulated bands vs 0.795 native) but are required to resolve the narrow
absorption features (mean depth R² vs native 0.965 EMIT, 0.904 PRISMA, -0.623 Sentinel-2).

## 1. Introduction

Operational burn-severity mapping relies on the differenced Normalized Burn Ratio (dNBR), a
two-band ratio that collapses ground condition into one scalar: a 50%-char/50%-canopy pixel
and a 100%-moderately-scorched pixel can yield identical dNBR despite very different
post-fire ecology. Tanager-1's 426 contiguous bands (380–2500 nm) resolve the distinct
absorption features of char, photosynthetic vegetation (PV), non-photosynthetic vegetation
(NPV), and soil, enabling spectral unmixing (MESMA; Roberts et al. 1998) to recover *what is on
the ground*, not just *how much changed*. The same fine sampling resolves narrow
water-absorption features (970, 1200, 1700, 2100 nm), the physical basis of canopy water
retrieval.

We apply this to the January 2025 Palisades and Hughes Fires using four Tanager-1 acquisitions
(Dec 15, 2024; Jan 23, 2025, two swaths; Apr 7, 2025). They are two disjoint pairs about 50 km
apart, not one time series: Palisades has a pre-fire and a post-fire scene, Hughes has a
post-fire and a spring scene. We also simulate EMIT, PRISMA, and Sentinel-2 band sets from the
same pixels to ask what the extra bands buy.

## 2. Methodology

**Burn extent (dNBR).** The pre-fire (Dec 15) and post-fire (Jan 23, swath 2) scenes overlap by
434 km², 85.6% of the pre-fire scene (`outputs/dnbr_overlap_analysis.md`). Both are masked for
nodata, cloud, and water and reprojected to a common 30 m UTM grid. The overlap covers the
western Palisades front; the easternmost part of the fire lies outside the pre-fire scene and
has no dNBR.

**Char fraction (MESMA).** The endmember library is built entirely from the USGS splib07a
spectral library (2 char, 13 chaparral PV, 4 cured-grass NPV, 4 soil spectra;
`scripts/build_fire_endmember_library.py`). The script reads the scene only for its band
centres and widths, so no image content informs the endmembers and comparisons against the
fire perimeter are out of sample. MESMA runs on the full Palisades post-fire swath
(`scripts/palisades_mesma.py`) and models 85.4% of valid land pixels (322,304 of 377,590 left
after the nodata, cloud, and water masks). A second char map, on the Dec 15 scene over the
earlier Franklin Fire scar, uses endmembers averaged from that image's own low-NBR pixels; it is
reported separately because its char fraction largely restates the threshold that defined the
char endmember.

**External references.** Fire perimeters are the NIFC/WFIGS interagency perimeters
(`data/reference/perimeters/`), including the Franklin and Kenneth Fires, which also lie in the
scene and would otherwise be counted as unburned reference area. Structure damage is the CAL FIRE
DINS survey; comparisons use `Destroyed (>50%)` vs `No Damage` points.

**Canopy water content (spectral indices).** On the Apr 7, 2025 scene (902,891 px, 683,948
valid after masking, 75.8%; `outputs/pipeline_report.md`) we compute narrowband water indices
(SAI970, SAI1200, three NDWI variants, the Peñuelas Water Index) and convex-hull
continuum-removal band depths at the water-absorption centres. These are relative
water-content indicators, not a calibrated LFMC percentage. To test whether a calibrated LFMC
regression is possible, notebook 03 checks the Globe-LFMC 2.0 field record: 18,612 SoCal shrub
observations from 60 sites, ending 2023-01-30. Sixty sites over a ~230×165 km box against an
~18–30 km swath gives on the order of one site per scene, and the record ends about two years
before the scenes. That is too few sites, too stale, to train a regression, so no LFMC map is
produced. The `train_lfmc_plsr`/`predict_lfmc` functions stay in the toolkit for when colocated
field data exists.

**Hughes two-date comparison.** The Jan 23 swath 1 and Apr 7 scenes overlap over the Hughes
Fire, 74 days apart. Mean NBR is computed inside the WFIGS Hughes perimeter, on pixels both
scenes cover, and outside it in the same frame as a seasonal control
(`scripts/generate_social_animations.py`).

**Sensor comparison.** Native Tanager reflectance is convolved with literature-derived spectral
response functions (Gaussian band models from each sensor's published band centres and FWHM,
not the manufacturers' measured SRF files) to simulate EMIT (285 bands), PRISMA (239), and
Sentinel-2 MSI (10). Endmember-free products (NBR, NDVI, continuum-removed absorption depths) are
scored by R² against native Tanager on a 128×128 crop (12,539 valid pixels). Char fraction is
re-run with the USGS library on each simulated band set over the full Palisades swath and scored
against the same perimeter and DINS references (`scripts/sensor_comparison_usgs.py`,
`outputs/sensor_comparison_usgs.md`).

## 3. Results

All values below are recomputed by `scripts/verify_published_numbers.py` into
`outputs/published_numbers_check.md`, or come from the artifact named beside them.

**Burn extent against the official perimeter.**

| Product | Median inside Palisades | Median outside every perimeter | AUC | n inside / outside |
|---|---|---|---|---|
| dNBR (land pixels) | 0.588 | 0.060 | 0.970 | 32,915 / 73,196 |
| Char fraction (USGS library) | 0.389 | 0.000 | 0.795 | 65,659 / 243,140 |

The dNBR footprint is narrower than the char swath, so the two rows use different pixel sets
(char counts from `outputs/palisades_char_validation.md`). Told nothing about where anything
burned, the library also places char inside the two other perimeters in the scene: median 0.389
in Palisades, 0.337 in Franklin (n=11,107), and 0.575 in Kenneth (n=2,539). Inside Palisades,
char is high in wildland and absent in built-up areas: within 100 m of a surveyed structure the
median is 0.000 (AUC 0.580 vs outside all perimeters, n=20,201), elsewhere 0.500 (AUC 0.891,
n=45,458). The split has no fixed definition; the direction holds at every threshold from 0 to
300 m.

On the Dec 15 scene, the image-derived Franklin map gives mean char 0.490 inside the Franklin
perimeter vs 0.050 outside every perimeter (medians 0.580 / 0.000; AUC 0.774). Because its char
endmember was averaged from the image's own low-NBR pixels, this is a weaker test than the
Palisades result.

**Structure damage (CAL FIRE DINS).** DINS is structure-level truth scored against a 30 m pixel
product, so a destroyed house on a defended lot can sit in a low-dNBR pixel.

| Comparison (`Destroyed (>50%)` vs `No Damage`) | Result | n destroyed / no damage |
|---|---|---|
| Char fraction AUC, all points with char modelled | 0.530 | 4,114 / 3,257 |
| Char vs dNBR AUC, points where both are defined | 0.532 / 0.721 | 856 / 664 |
| dNBR median, in-frame points with dNBR | 0.375 / 0.234 | 869 / 679 |
| Urban-extended library, debris fraction AUC | 0.672 (median 0.337 vs 0.000) | 4,128 / 3,262 |
| Urban-extended library, char fraction AUC | 0.506 | 4,128 / 3,262 |

Char fraction does not separate destroyed from undamaged structures. dNBR over the same points
does, modestly, so the damage signal is present in the imagery at 30 m; the null is a property
of char as a quantity. At destroyed structures MESMA puts the mass on soil, and adding USGS
building-material and debris spectra moves the damage signal onto a debris class rather than
onto char. Char fraction is a wildland-fuel combustion product, not a structure-damage product.

**Canopy water content.** The indices rank pixels by absorption depth on the Apr 7 scene but do
not report a moisture percentage, and no calibrated LFMC map is produced (§2). An earlier
revision trained a regression on targets generated in the notebook by scaling injected
absorption features with a randomly assigned LFMC; its score measured that formula rather than
spectroscopy, and both it and its map have been removed.

**Hughes Fire, Jan 23 → Apr 7.** Mean NBR inside the WFIGS perimeter rose from -0.330 to
-0.012 (n=14,877 pixels, the 32% of the perimeter's 46,850 that both scenes cover). Unburned
land outside the perimeter in the same frame rose from 0.042 to 0.233 (n=61,669). Unburned hills
rose 0.191 over the same 74 days, so the inside rise of 0.318 is not all regrowth: much of it is
seasonal green-up, and the burn was still well below its surroundings in April. Two dates
support no recovery rate or recovery date.

**Sensor comparison.** Endmember-free products, mean R² vs native Tanager on the 128×128 crop,
and USGS-library char fraction on the full Palisades swath:

| Product | Tanager (native) | EMIT (285 bd) | PRISMA (239 bd) | Sentinel-2 (10 bd) |
|---|---|---|---|---|
| NBR/NDVI (mean R² vs native) | 1.00 | 0.999 | 0.995 | 0.996 |
| Absorption depth, 970–2100 nm (mean R² vs native) | 1.00 | 0.965 | 0.904 | -0.623 |
| Char fraction, perimeter AUC | 0.795 | 0.795 | 0.793 | 0.807 |
| Char fraction, DINS AUC | 0.530 | 0.530 | 0.531 | 0.612 |
| Char fraction (R² vs native, full swath) | 1.00 | 0.985 | 0.986 | 0.731 |

Broadband indices are sensor-invariant. Narrow absorption-feature depth is not: negative R² for
Sentinel-2 means its 10 bands, with none between 865 and 1610 nm, do worse than predicting the
mean. For char fraction, the extra bands buy nothing against the external references: the
Sentinel-2-band map separates the perimeter at least as well as native Tanager. The char R² vs
native is not a stable property of a sensor. Notebook 05, with image-derived endmembers on the
crop, gives 0.991 / 0.957 / 0.361; the USGS library on the same crop gives anything from -3.89 to
0.65 for Sentinel-2 depending only on which bands MESMA sees. R² vs native measures how much of
the 426-band product survives losing bands, not whether either map is correct.

## 4. Discussion

**Significance.** Tanager's bands earn their keep on the physics that needs them. Burn extent,
from either dNBR or char fraction, is recoverable from a broadband band set. The narrow water
and cellulose absorption features at 970, 1200, 1700, and 2100 nm are not: they survive
resampling to EMIT and PRISMA and collapse at Sentinel-2's 10 bands. Char fraction adds what
dNBR cannot say (that a burned pixel is char rather than bare soil or dry grass) and was
validated out of sample against an official perimeter with an endmember library that never saw
the image.

**Limitations.** (1) **Simulated sensors.** Only band positions and widths change; real EMIT,
PRISMA, or Sentinel-2 data would also differ in pixel size, noise, and acquisition date.
(2) **No validated severity classes.** A BAER Soil Burn Severity raster for the Hughes Fire was
examined as a training reference, but it carries no metadata, its class proportions disagree
with the published USDA summary, and the Tanager scene is one day after ignition while BAER is
mapped after containment. No severity-class accuracy is reported. (3) **Partial dNBR coverage.**
The pre-fire scene stops west of the Pacific Palisades neighbourhood, so dNBR covers only the
western part of the fire. (4) **No calibrated LFMC.** Field LFMC sites are too sparse for a
swath and the SoCal record ends two years before the scenes; the water products are relative
indices. (5) **Two dates per fire.** The four downloaded scenes (of 11 cataloged) form two
disjoint pairs, so neither fire has a recovery series, and the Hughes comparison needs its
seasonal control to be read at all.

**Future work.** Retrieve leaf water content by physics-based PROSPECT/PROSAIL inversion, which
needs no scene-specific field training and sidesteps the colocation problem; source a severity
reference with recoverable provenance (a verified BAER/MTBS product or field CBI plots); and
download the remaining cataloged scenes to build a recovery series on one footprint, with a
no-fire control over the same interval.

## References

- Roberts, D. A., et al. (1998). Mapping chaparral using multiple endmember spectral mixture
  models. *Remote Sensing of Environment*, 65(3), 267–279.
- Quintano, C., et al. (2023). Fire severity mapping from PRISMA hyperspectral imagery via
  MESMA. *Remote Sensing of Environment*, 293, 113670. DOI: 10.1016/j.rse.2023.113670.
- Roberts, D. A., et al. (2006). Evaluation of live fuel moisture via imaging spectrometry.
  *J. Geophys. Res.* DOI: 10.1029/2005JG000113.
- Key, C. H., & Benson, N. C. (2006). Composite Burn Index and Normalized Burn Ratio. FIREMON,
  USDA Forest Service.
- Kokaly, R. F., et al. (2017). USGS Spectral Library Version 7 Data. U.S. Geological Survey
  data release. DOI: 10.5066/F7RR1WDJ.
- Veraverbeke, S., et al. (2018). Hyperspectral remote sensing of fire: review.
  *Remote Sensing of Environment*, 216, 105–121. DOI: 10.1016/j.rse.2018.06.020.
- Ward-Baranyay, Coleman et al. (2026). AVIRIS-3 Rapid Response to January 2025 Los Angeles
  Wildfires. *Geophysical Research Letters*. DOI: 10.1029/2025GL118756.
- Yebra, M., et al. (2024). Globe-LFMC 2.0: training/validation dataset for LFMC. *Scientific
  Data*. DOI: 10.1038/s41597-024-03159-6.
