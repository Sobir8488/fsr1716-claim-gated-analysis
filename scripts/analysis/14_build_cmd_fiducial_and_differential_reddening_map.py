# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:38:24 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
except Exception:
    cKDTree = None

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST_FILE = OUT / "11_hst_mgcs_photometry_with_masses.csv"

FID_OUT = OUT / "17_hst_cmd_fiducial_sequence.csv"
DR_OUT = OUT / "17_hst_differential_reddening_map.csv"
HST_DR_OUT = OUT / "17_hst_photometry_with_DR_diagnostics.csv"
SUMMARY_OUT = OUT / "17_hst_CMD_DR_summary.csv"

# MGCS pixel-frame parameters
XREF = 5000.0
YREF = 5000.0
SCALE_MAS_PIX = 40.0
SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

# Differential reddening vector approximation:
# A_F606W/E(B-V)=2.87, A_F814W/E(B-V)=1.84
# E(F606W-F814W)=1.03 E(B-V)
A606_OVER_ECOLOR = 2.87 / (2.87 - 1.84)
A814_OVER_ECOLOR = 1.84 / (2.87 - 1.84)

MAG_BIN_WIDTH = 0.25
MIN_STARS_PER_BIN = 40
N_NEIGHBORS = 75

h = pd.read_csv(HST_FILE)

def num(c):
    return pd.to_numeric(h[c], errors="coerce") if c in h.columns else pd.Series(np.nan, index=h.index)

# Correct HST radius from MGCS pixel frame
h["R_deg_fixed_AST"] = np.sqrt(
    (num("x") - XREF) ** 2 + (num("y") - YREF) ** 2
) * SCALE_DEG_PIX

h["color_F606W_F814W"] = num("F606W") - num("F814W")

# Clean ACSWFC reference sample for ridge-line construction
ref_mask = (
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False) &
    (num("F606W") > 0) &
    (num("F814W") > 0) &
    (num("F606W_err") > 0) &
    (num("F814W_err") > 0) &
    (num("F606W_err") < 0.10) &
    (num("F814W_err") < 0.10) &
    (h["color_F606W_F814W"] > 0.5) &
    (h["color_F606W_F814W"] < 4.5) &
    (num("F606W") > 19.0) &
    (num("F606W") < 29.5)
)

ref = h[ref_mask].copy()

print("Reference sample for fiducial:", len(ref))

# Build median CMD ridge line: color as a function of F606W
mmin = np.floor(ref["F606W"].min() / MAG_BIN_WIDTH) * MAG_BIN_WIDTH
mmax = np.ceil(ref["F606W"].max() / MAG_BIN_WIDTH) * MAG_BIN_WIDTH
edges = np.arange(mmin, mmax + MAG_BIN_WIDTH, MAG_BIN_WIDTH)

fid_rows = []

for i in range(len(edges) - 1):
    lo, hi = edges[i], edges[i + 1]
    q = ref[(ref["F606W"] >= lo) & (ref["F606W"] < hi)].copy()

    if len(q) < MIN_STARS_PER_BIN:
        continue

    color = q["color_F606W_F814W"].to_numpy(float)
    mag = q["F606W"].to_numpy(float)

    cmed = np.nanmedian(color)
    cmad = 1.4826 * np.nanmedian(np.abs(color - cmed))

    # sigma-clipped median
    if np.isfinite(cmad) and cmad > 0:
        qq = q[np.abs(q["color_F606W_F814W"] - cmed) < 2.5 * cmad]
    else:
        qq = q

    fid_rows.append({
        "F606W_bin_min": lo,
        "F606W_bin_max": hi,
        "F606W_mid": 0.5 * (lo + hi),
        "N": len(q),
        "N_clip": len(qq),
        "color_median": np.nanmedian(qq["color_F606W_F814W"]),
        "color_mad_sigma": 1.4826 * np.nanmedian(np.abs(qq["color_F606W_F814W"] - np.nanmedian(qq["color_F606W_F814W"]))),
        "F814W_fiducial": 0.5 * (lo + hi) - np.nanmedian(qq["color_F606W_F814W"])
    })

fid = pd.DataFrame(fid_rows)

if len(fid) < 5:
    raise RuntimeError("Fiducial sequence uchun yetarli bin topilmadi.")

fid.to_csv(FID_OUT, index=False)

print("Saved fiducial:", FID_OUT)
print(fid.head().to_string(index=False))

# Interpolate fiducial color for all stars
h["fiducial_color_at_F606W"] = np.interp(
    num("F606W"),
    fid["F606W_mid"],
    fid["color_median"],
    left=np.nan,
    right=np.nan
)

h["cmd_color_residual"] = h["color_F606W_F814W"] - h["fiducial_color_at_F606W"]

# Reference stars for local differential-reddening map
dr_ref = h[
    ref_mask &
    h["cmd_color_residual"].notna() &
    (h["cmd_color_residual"].abs() < 0.8)
].copy()

print("DR reference stars:", len(dr_ref))

if cKDTree is None:
    raise RuntimeError("scipy.spatial.cKDTree kerak. scipy o‘rnatilgan bo‘lishi kerak.")

xy = dr_ref[["x", "y"]].astype(float).to_numpy()
tree = cKDTree(xy)

all_xy = h[["x", "y"]].astype(float).to_numpy()
k = min(N_NEIGHBORS, len(dr_ref))

dist, idx = tree.query(all_xy, k=k)

if k == 1:
    idx = idx[:, None]

resid_ref = dr_ref["cmd_color_residual"].to_numpy(float)

local_delta_color = np.nanmedian(resid_ref[idx], axis=1)

# Zero-point: set median correction to zero
local_delta_color = local_delta_color - np.nanmedian(local_delta_color)

h["delta_E_F606W_F814W_local"] = local_delta_color

# Diagnostic dereddened magnitudes; do NOT overwrite original F606W/F814W
h["F606W_DRcorr"] = num("F606W") - A606_OVER_ECOLOR * h["delta_E_F606W_F814W_local"]
h["F814W_DRcorr"] = num("F814W") - A814_OVER_ECOLOR * h["delta_E_F606W_F814W_local"]
h["color_DRcorr"] = h["F606W_DRcorr"] - h["F814W_DRcorr"]

# Residual after correction
h["fiducial_color_at_F606W_DRcorr"] = np.interp(
    h["F606W_DRcorr"],
    fid["F606W_mid"],
    fid["color_median"],
    left=np.nan,
    right=np.nan
)
h["cmd_color_residual_DRcorr"] = h["color_DRcorr"] - h["fiducial_color_at_F606W_DRcorr"]

# Save spatial map using binned x/y grid
map_rows = []
nx = 20
ny = 20
xedges = np.linspace(np.nanmin(h["x"]), np.nanmax(h["x"]), nx + 1)
yedges = np.linspace(np.nanmin(h["y"]), np.nanmax(h["y"]), ny + 1)

for i in range(nx):
    for j in range(ny):
        m = (
            (h["x"] >= xedges[i]) &
            (h["x"] < xedges[i + 1]) &
            (h["y"] >= yedges[j]) &
            (h["y"] < yedges[j + 1])
        )
        q = h[m]
        if len(q) == 0:
            continue
        map_rows.append({
            "x_min": xedges[i],
            "x_max": xedges[i + 1],
            "y_min": yedges[j],
            "y_max": yedges[j + 1],
            "x_mid": 0.5 * (xedges[i] + xedges[i + 1]),
            "y_mid": 0.5 * (yedges[j] + yedges[j + 1]),
            "N": len(q),
            "delta_E_F606W_F814W_median": np.nanmedian(q["delta_E_F606W_F814W_local"]),
            "delta_E_F606W_F814W_std": np.nanstd(q["delta_E_F606W_F814W_local"]),
        })

drmap = pd.DataFrame(map_rows)
drmap.to_csv(DR_OUT, index=False)
h.to_csv(HST_DR_OUT, index=False)

# Summary
before = h.loc[ref_mask, "cmd_color_residual"]
after = h.loc[ref_mask, "cmd_color_residual_DRcorr"]

summary = pd.DataFrame([{
    "N_fiducial_reference": len(ref),
    "N_DR_reference": len(dr_ref),
    "N_neighbors": k,
    "fiducial_bins": len(fid),
    "delta_color_min": np.nanmin(h["delta_E_F606W_F814W_local"]),
    "delta_color_max": np.nanmax(h["delta_E_F606W_F814W_local"]),
    "delta_color_std": np.nanstd(h["delta_E_F606W_F814W_local"]),
    "cmd_residual_sigma_before": 1.4826 * np.nanmedian(np.abs(before - np.nanmedian(before))),
    "cmd_residual_sigma_after": 1.4826 * np.nanmedian(np.abs(after - np.nanmedian(after))),
    "improvement_factor": (
        (1.4826 * np.nanmedian(np.abs(before - np.nanmedian(before)))) /
        (1.4826 * np.nanmedian(np.abs(after - np.nanmedian(after))))
    )
}])

summary.to_csv(SUMMARY_OUT, index=False)

print("\nSaved:")
print(FID_OUT)
print(DR_OUT)
print(HST_DR_OUT)
print(SUMMARY_OUT)

print("\nSummary:")
print(summary.T.to_string())