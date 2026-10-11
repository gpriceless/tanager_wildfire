# FireSpec — Project Summary

**Hyperspectral Wildfire Analysis for Planet Tanager-1**
Gabriel Price · github.com/gpriceless/tanager_wildfire · MIT License

---

## What FireSpec Does

FireSpec is an open-source Python toolkit that turns Tanager-1's 426-band hyperspectral
imagery into wildfire products no broadband sensor can match. Using the January 2025 Los
Angeles wildfires (Palisades and Hughes fires) as the case study, FireSpec demonstrates:

- **Sub-pixel char-fraction mapping** via MESMA spectral unmixing against a USGS spectral
  library — decomposing each 30 m pixel into char, vegetation, and soil fractions, validated
  out of sample against the official Palisades perimeter
- **Relative water-content mapping** from resolved 970/1200/2100 nm absorption features (no
  calibrated live-fuel-moisture product)
- **Two-date recovery comparisons** on 4 acquisitions forming two disjoint footprint pairs
  about 50 km apart (Palisades: Dec 2024 → Jan 2025; Hughes: Jan → Apr 2025)
- **Quantified sensor comparison** — Tanager-1 vs simulated EMIT, PRISMA, and Sentinel-2
  band sets

## Key Results

| Product | Result |
|---|---|
| Char fraction | USGS-library MESMA char fraction, built with no image content, separates the official Palisades perimeter at AUC **0.795** (median 0.389 inside vs 0.000 outside every known perimeter) and places char inside all three perimeters in the scene (Franklin 0.337, Kenneth 0.575). It complements dNBR (perimeter AUC 0.970) by saying what the burned surface is made of |
| Structure damage | Neither product resolves the CAL FIRE DINS survey well: char AUC 0.530 (near chance), dNBR AUC 0.721 on shared points. A 30 m pixel is wider than a house |
| Sensor comparison | Against the official perimeter, the char map is as good from 10 simulated Sentinel-2 bands (AUC 0.807) as from 426 (0.795), with EMIT 0.795 and PRISMA 0.793. What the extra bands buy is the narrow absorption features: depth R² vs native Tanager is 0.965 (EMIT), 0.904 (PRISMA), **−0.623** (Sentinel-2), while broadband NBR/NDVI hold at 0.999 / 0.995 / 0.996 |
| Water-content mapping | SAI970, SAI1200, continuum-removal depths at 4 absorption centers — relative indices that resolve individual features a 10-band sensor blurs together |
| Recovery comparison | Hughes Fire, 23 Jan → 7 Apr 2025: mean NBR inside the perimeter rises from −0.330 to −0.012, but unburned land outside rises from 0.042 to 0.233 over the same 74 days, so most of the inside rise is seasonal |

## Why Tanager-1 Matters Here

Operational fire mapping uses dNBR — a two-band ratio that treats a 50%-char/50%-canopy
pixel and a 100%-moderately-scorched pixel as identical. Tanager-1's 426 contiguous 5 nm
bands let MESMA recover *what is on the ground*, not just *how much changed*. The sensor
comparison quantifies this: broadband indices (NBR, NDVI) show R² > 0.99 across all
sensors — they cannot distinguish Tanager from Sentinel-2 — and the char map separates the
fire perimeter equally well from any band set. But the narrow absorption depths collapse
below hyperspectral resolution (Sentinel-2 has no band between 865 and 1610 nm), exposing
the information that only contiguous bands preserve. More bands did not map the burn
better; they resolved what it is made of.

## Toolkit Design

FireSpec is pip-installable (`pip install -e .`), STAC-native (no authentication required
for data access), and ships 1,122 passing tests. Five annotated Jupyter notebooks reproduce
every result from raw data. The API covers the full pipeline: scene I/O, quality masking,
spectral operations, endmember extraction, MESMA unmixing, severity classification,
water-content indices, cross-sensor simulation, and interactive visualization.

## Limitations (stated honestly)

The BAER severity reference is provisional (unverifiable provenance), so the char-fraction
product is untested against soil burn severity and has no ash class; no calibrated LFMC
map is produced (insufficient colocated field data — an area-ratio limit, not fixable with
more data); temporal recovery uses only 2 overlap pairs from 4 of 11 cataloged scenes, on
different landscapes; the sensor comparison resamples Tanager pixels to each instrument's
bands and does not model pixel size, noise, or acquisition date, and R² vs native measures
closeness to the 426-band product, not correctness. Each caveat travels with its number
throughout the memo and notebooks.

## Links

- **Repository:** github.com/gpriceless/tanager_wildfire
- **Technical memo:** docs/technical-memo.md (full methodology and results)
- **Notebooks:** 5 end-to-end workflows in `notebooks/`
- **API reference:** docs/api-reference.md
