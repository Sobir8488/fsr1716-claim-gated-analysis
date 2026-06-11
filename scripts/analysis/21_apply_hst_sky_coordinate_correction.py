# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 19:31:49 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST = OUT / "22_hst_gaiahst_empirical_membership_table.csv"
OLD_SUMMARY = OUT / "23_hst_inner_structure_summary.csv"
OLD_COMPARE = OUT / "23_gaia_hst_structure_comparison.csv"

NEW_SUMMARY = OUT / "23b_hst_inner_structure_summary_skycoord_FIXED.csv"
NEW_COMPARE = OUT / "23b_gaia_hst_structure_comparison_skycoord_FIXED.csv"
NEW_TEXT = OUT / "23b_hst_inner_structure_manuscript_ready_skycoord_FIXED.txt"

BEST_CASE = "HST_member_AST_weighted"

MAX_PHOT_ERR = 0.30
MIN_COMPLETENESS = 0.50


def num(df, c):
    if c not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[c], errors="coerce")


def weighted_mean(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.sum(x[m] * w[m]) / np.sum(w[m]))


def shape_sky(ra_deg, dec_deg, w):
    ra_deg = np.asarray(ra_deg, dtype=float)
    dec_deg = np.asarray(dec_deg, dtype=float)
    w = np.asarray(w, dtype=float)

    m = np.isfinite(ra_deg) & np.isfinite(dec_deg) & np.isfinite(w) & (w > 0)
    if m.sum() < 30:
        return {
            "ra_centroid_deg_FIXED": np.nan,
            "dec_centroid_deg_FIXED": np.nan,
            "ellipticity_sky_FIXED": np.nan,
            "PA_sky_deg_E_of_N_FIXED": np.nan,
            "a_sky_arcsec_FIXED": np.nan,
            "b_sky_arcsec_FIXED": np.nan,
        }

    ra = ra_deg[m]
    dec = dec_deg[m]
    ww = w[m]

    ra0 = weighted_mean(ra, ww)
    dec0 = weighted_mean(dec, ww)

    east = (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    north = (dec - dec0) * 3600.0

    east0 = weighted_mean(east, ww)
    north0 = weighted_mean(north, ww)

    de = east - east0
    dn = north - north0

    ww = ww / np.sum(ww)

    cxx = np.sum(ww * de * de)
    cyy = np.sum(ww * dn * dn)
    cxy = np.sum(ww * de * dn)

    cov = np.array([[cxx, cxy], [cxy, cyy]])

    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    a = np.sqrt(vals[0])
    b = np.sqrt(vals[1])
    e = 1.0 - b / a if a > 0 else np.nan

    # PA east of north
    v_east, v_north = vecs[:, 0]
    pa = (np.degrees(np.arctan2(v_east, v_north)) + 180.0) % 180.0

    return {
        "ra_centroid_deg_FIXED": ra0,
        "dec_centroid_deg_FIXED": dec0,
        "ellipticity_sky_FIXED": e,
        "PA_sky_deg_E_of_N_FIXED": pa,
        "a_sky_arcsec_FIXED": a,
        "b_sky_arcsec_FIXED": b,
    }


# Load
h = pd.read_csv(HST)
summary = pd.read_csv(OLD_SUMMARY)
compare = pd.read_csv(OLD_COMPARE)

# Correct coordinate columns
RA_COL = "RAEpoch_1"
DEC_COL = "DEEpoch_1"

if RA_COL not in h.columns or DEC_COL not in h.columns:
    raise ValueError("Correct sky-coordinate columns RAEpoch_1/DEEpoch_1 not found.")

# Use best-case pixel centroid and R90 from old summary
best = summary[summary["case"] == BEST_CASE].iloc[0]

x0 = float(best["x_centroid_pix"])
y0 = float(best["y_centroid_pix"])
R90_deg = float(best["R90_deg"])

# MGCS pixel scale
SCALE_DEG_PIX = 40.0 / 1000.0 / 3600.0

# Build same clean structural sample
if "AST_C_F606W" in h.columns:
    C = num(h, "AST_C_F606W")
elif "C_use" in h.columns:
    C = num(h, "C_use")
elif "completeness_C" in h.columns:
    C = num(h, "completeness_C")
else:
    C = pd.Series(np.nan, index=h.index)

clean = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & num(h, "x").notna()
    & num(h, "y").notna()
    & num(h, RA_COL).notna()
    & num(h, DEC_COL).notna()
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
    & C.notna()
    & (C >= MIN_COMPLETENESS)
].copy()

# Weight
if "weight_member_AST" in clean.columns:
    w = num(clean, "weight_member_AST")
else:
    w = pd.Series(1.0, index=clean.index)

# R from pixel centroid
clean["R_deg_from_best_HST_centroid"] = np.sqrt(
    (num(clean, "x") - x0) ** 2 +
    (num(clean, "y") - y0) ** 2
) * SCALE_DEG_PIX

inner = clean[clean["R_deg_from_best_HST_centroid"] <= R90_deg].copy()

sky_fixed = shape_sky(
    num(inner, RA_COL),
    num(inner, DEC_COL),
    w.loc[inner.index]
)

print("Clean sample:", len(clean))
print("Inner R<=R90 sample:", len(inner))
print("Fixed sky result:")
for k, v in sky_fixed.items():
    print(k, v)

# Update summary
summary_fixed = summary.copy()
row = summary_fixed["case"] == BEST_CASE

for k, v in sky_fixed.items():
    summary_fixed.loc[row, k] = v

summary_fixed.loc[row, "sky_coordinate_columns_FIXED"] = f"{RA_COL},{DEC_COL}"
summary_fixed.loc[row, "sky_coordinate_note"] = (
    "Fixed sky centroid/shape uses RAEpoch_1/DEEpoch_1. "
    "The older ra/dec columns are not used because they do not match the FSR 1716 sky position."
)

summary_fixed.to_csv(NEW_SUMMARY, index=False)

# Update comparison
compare_fixed = compare.copy()

compare_fixed.loc[0, "HST_centroid_RA_deg_FIXED"] = sky_fixed["ra_centroid_deg_FIXED"]
compare_fixed.loc[0, "HST_centroid_Dec_deg_FIXED"] = sky_fixed["dec_centroid_deg_FIXED"]
compare_fixed.loc[0, "HST_ellipticity_sky_FIXED"] = sky_fixed["ellipticity_sky_FIXED"]
compare_fixed.loc[0, "HST_PA_sky_deg_E_of_N_FIXED"] = sky_fixed["PA_sky_deg_E_of_N_FIXED"]
compare_fixed.loc[0, "sky_coordinate_columns_FIXED"] = f"{RA_COL},{DEC_COL}"
compare_fixed.loc[0, "sky_coordinate_warning"] = (
    "Use FIXED sky-coordinate columns. Do not use previous HST_centroid_RA_deg/HST_centroid_Dec_deg "
    "from ra/dec columns."
)

compare_fixed.to_csv(NEW_COMPARE, index=False)

text = []
text.append("Corrected HST sky-coordinate structural parameters for FSR 1716")
text.append("=" * 68)
text.append("")
text.append(f"Correct coordinate columns: {RA_COL}, {DEC_COL}")
text.append(f"Clean ACS/WFC structural sample: N={len(clean)}")
text.append(f"Shape sample: R <= R90_HST, N={len(inner)}")
text.append("")
text.append(
    f"The corrected HST sky centroid is RA={sky_fixed['ra_centroid_deg_FIXED']:.6f} deg, "
    f"Dec={sky_fixed['dec_centroid_deg_FIXED']:.6f} deg."
)
text.append(
    f"The HST inner sky-plane ellipticity is e={sky_fixed['ellipticity_sky_FIXED']:.3f}, "
    f"with PA={sky_fixed['PA_sky_deg_E_of_N_FIXED']:.2f} deg east of north."
)
text.append(
    "The earlier ra/dec columns are not used for sky-coordinate interpretation because they do not match "
    "the literature position of FSR 1716. Pixel-frame centroid, R50, and R90 from the previous structural "
    "table remain valid."
)

NEW_TEXT.write_text("\n".join(text), encoding="utf-8")

print("\nSaved:")
print(NEW_SUMMARY)
print(NEW_COMPARE)
print(NEW_TEXT)

print("\nText:")
print(NEW_TEXT.read_text(encoding="utf-8"))