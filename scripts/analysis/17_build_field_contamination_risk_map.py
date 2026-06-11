# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:52:47 2026

@author: USER
"""
# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST = OUT / "18_hst_DRcorrected_photometry_with_masses.csv"

STAR_OUT = OUT / "20_hst_field_contamination_star_table.csv"
MAP_OUT = OUT / "20_hst_field_contamination_probability_map.csv"
RADIAL_OUT = OUT / "20_hst_field_contamination_radial_profile.csv"
SUMMARY_OUT = OUT / "20_hst_field_contamination_summary.csv"

# MGCS pixel-frame radius
XREF = 5000.0
YREF = 5000.0
SCALE_MAS_PIX = 40.0
SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

# Clean photometric selection
MAX_PHOT_ERR = 0.30
MIN_COMPLETENESS = 0.50
MAG_MIN = 19.0
MAG_MAX = 29.5

# CMD and PM thresholds
CMD_RESID_SOFT = 0.25
CMD_RESID_HARD = 0.45
PM_D_FIELD = 3.0

GRID_NX = 20
GRID_NY = 20
MIN_CELL_N = 20
MIN_PM_CELL_N = 5


def num(df, c):
    if c not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[c], errors="coerce")


def robust_sigma(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if mad <= 0:
        return np.nanstd(x)
    return 1.4826 * mad


def logistic01(x, x0, scale):
    return 1.0 / (1.0 + np.exp(-(x - x0) / scale))


def weighted_mean(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.sum(x[m] * w[m]) / np.sum(w[m]))


h = pd.read_csv(HST)

# ---------------------------------------------------------------------
# Radius and base clean sample
# ---------------------------------------------------------------------
h["R_deg_fixed"] = np.sqrt(
    (num(h, "x") - XREF) ** 2 +
    (num(h, "y") - YREF) ** 2
) * SCALE_DEG_PIX

h["R_deg"] = h["R_deg_fixed"]

# Use DR-corrected colour residual if available
if "cmd_color_residual_DRcorr" not in h.columns:
    if "color_DRcorr" in h.columns and "fiducial_color_at_F606W_DRcorr" in h.columns:
        h["cmd_color_residual_DRcorr"] = num(h, "color_DRcorr") - num(h, "fiducial_color_at_F606W_DRcorr")
    else:
        h["cmd_color_residual_DRcorr"] = np.nan

# Completeness
if "AST_C_F606W" in h.columns:
    h["C_use"] = num(h, "AST_C_F606W")
elif "completeness_C" in h.columns:
    h["C_use"] = num(h, "completeness_C")
else:
    h["C_use"] = np.nan

h["weight"] = np.where(
    h["C_use"].notna() & (h["C_use"] > 0),
    1.0 / np.maximum(h["C_use"], 0.05),
    np.nan
)

clean_mask = (
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & (num(h, "F606W_DRcorr") > MAG_MIN)
    & (num(h, "F606W_DRcorr") < MAG_MAX)
    & (num(h, "F814W_DRcorr") > 0)
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
    & h["cmd_color_residual_DRcorr"].notna()
    & h["C_use"].notna()
    & (h["C_use"] >= MIN_COMPLETENESS)
    & num(h, "x").notna()
    & num(h, "y").notna()
)

clean = h[clean_mask].copy()

print("Clean ACSWFC sample:", len(clean))

# ---------------------------------------------------------------------
# CMD contamination score
# ---------------------------------------------------------------------
abs_resid = np.abs(num(clean, "cmd_color_residual_DRcorr"))

clean["cmd_outlier_flag_soft"] = (abs_resid >= CMD_RESID_SOFT).astype(int)
clean["cmd_outlier_flag_hard"] = (abs_resid >= CMD_RESID_HARD).astype(int)

# Smooth CMD probability: 0 near sequence, increases for broad/off-sequence stars
clean["p_contam_CMD"] = logistic01(abs_resid, x0=CMD_RESID_SOFT, scale=0.07)

# ---------------------------------------------------------------------
# PM contamination score for Gaia/HST-linked subset
# ---------------------------------------------------------------------
pmra_col = "pmra_masyr" if "pmra_masyr" in clean.columns else None
pmde_col = "pmdec_masyr" if "pmdec_masyr" in clean.columns else None

clean["pm_D"] = np.nan
clean["pm_field_flag"] = np.nan
clean["p_contam_PM"] = np.nan

if pmra_col and pmde_col:
    pm_mask = num(clean, pmra_col).notna() & num(clean, pmde_col).notna()

    pm_sample = clean[pm_mask].copy()

    print("Finite PM in clean sample:", len(pm_sample))

    if len(pm_sample) >= 30:
        mu_ra0 = np.nanmedian(num(pm_sample, pmra_col))
        mu_de0 = np.nanmedian(num(pm_sample, pmde_col))

        sig_ra = robust_sigma(num(pm_sample, pmra_col) - mu_ra0)
        sig_de = robust_sigma(num(pm_sample, pmde_col) - mu_de0)

        if not np.isfinite(sig_ra) or sig_ra <= 0:
            sig_ra = np.nanstd(num(pm_sample, pmra_col))
        if not np.isfinite(sig_de) or sig_de <= 0:
            sig_de = np.nanstd(num(pm_sample, pmde_col))

        dra = (num(clean, pmra_col) - mu_ra0) / sig_ra
        dde = (num(clean, pmde_col) - mu_de0) / sig_de

        clean["pm_D"] = np.sqrt(dra**2 + dde**2)
        clean["pm_field_flag"] = (clean["pm_D"] >= PM_D_FIELD).astype(float)
        clean.loc[~pm_mask, "pm_field_flag"] = np.nan

        clean["p_contam_PM"] = logistic01(clean["pm_D"], x0=PM_D_FIELD, scale=0.6)

        print("PM center:")
        print("mu_ra0 =", mu_ra0)
        print("mu_de0 =", mu_de0)
        print("sig_ra =", sig_ra)
        print("sig_de =", sig_de)
    else:
        print("PM subset too small for PM contamination score.")
else:
    print("PM columns not found; PM score skipped.")

# ---------------------------------------------------------------------
# Spatial grid contamination map
# ---------------------------------------------------------------------
x = num(clean, "x")
y = num(clean, "y")

x_edges = np.linspace(np.nanmin(x), np.nanmax(x), GRID_NX + 1)
y_edges = np.linspace(np.nanmin(y), np.nanmax(y), GRID_NY + 1)

map_rows = []

clean["cell_ix"] = -1
clean["cell_iy"] = -1

for ix in range(GRID_NX):
    for iy in range(GRID_NY):
        m = (
            (num(clean, "x") >= x_edges[ix])
            & (num(clean, "x") < x_edges[ix + 1])
            & (num(clean, "y") >= y_edges[iy])
            & (num(clean, "y") < y_edges[iy + 1])
        )

        idx = clean.index[m]
        if len(idx) == 0:
            continue

        clean.loc[idx, "cell_ix"] = ix
        clean.loc[idx, "cell_iy"] = iy

        q = clean.loc[idx].copy()

        w = num(q, "weight")

        cmd_soft = weighted_mean(q["cmd_outlier_flag_soft"], w)
        cmd_hard = weighted_mean(q["cmd_outlier_flag_hard"], w)
        p_cmd = weighted_mean(q["p_contam_CMD"], w)

        pm_available = q["pm_field_flag"].notna().sum()
        pm_field_frac = weighted_mean(q["pm_field_flag"], w) if pm_available >= MIN_PM_CELL_N else np.nan
        p_pm = weighted_mean(q["p_contam_PM"], w) if pm_available >= MIN_PM_CELL_N else np.nan

        # Combined empirical contamination-risk:
        # CMD dominates because PM exists only for a subset.
        if np.isfinite(p_pm):
            p_combined = 0.70 * p_cmd + 0.30 * p_pm
        else:
            p_combined = p_cmd

        map_rows.append({
            "cell_ix": ix,
            "cell_iy": iy,
            "x_min": x_edges[ix],
            "x_max": x_edges[ix + 1],
            "y_min": y_edges[iy],
            "y_max": y_edges[iy + 1],
            "x_mid": 0.5 * (x_edges[ix] + x_edges[ix + 1]),
            "y_mid": 0.5 * (y_edges[iy] + y_edges[iy + 1]),
            "N": len(q),
            "N_PM": int(pm_available),
            "R_deg_median": np.nanmedian(num(q, "R_deg")),
            "cmd_soft_outlier_fraction": cmd_soft,
            "cmd_hard_outlier_fraction": cmd_hard,
            "p_contam_CMD_cell": p_cmd,
            "pm_field_fraction": pm_field_frac,
            "p_contam_PM_cell": p_pm,
            "p_contam_empirical_cell": p_combined,
            "median_cmd_residual": np.nanmedian(num(q, "cmd_color_residual_DRcorr")),
            "sigma_cmd_residual": 1.4826 * np.nanmedian(
                np.abs(num(q, "cmd_color_residual_DRcorr") - np.nanmedian(num(q, "cmd_color_residual_DRcorr")))
            ),
            "C_median": np.nanmedian(num(q, "C_use")),
            "cell_reliable": bool(len(q) >= MIN_CELL_N)
        })

contam_map = pd.DataFrame(map_rows)

# Attach cell-level probability to stars
clean["p_contam_spatial_cell"] = np.nan

for _, row in contam_map.iterrows():
    m = (clean["cell_ix"] == row["cell_ix"]) & (clean["cell_iy"] == row["cell_iy"])
    clean.loc[m, "p_contam_spatial_cell"] = row["p_contam_empirical_cell"]

# Star-level combined empirical risk
clean["p_contam_empirical_star"] = np.nan

for idx, row in clean.iterrows():
    vals = []
    weights = []

    if np.isfinite(row["p_contam_CMD"]):
        vals.append(row["p_contam_CMD"])
        weights.append(0.45)

    if np.isfinite(row["p_contam_spatial_cell"]):
        vals.append(row["p_contam_spatial_cell"])
        weights.append(0.35)

    if np.isfinite(row["p_contam_PM"]):
        vals.append(row["p_contam_PM"])
        weights.append(0.20)

    if vals:
        vals = np.asarray(vals)
        weights = np.asarray(weights)
        clean.loc[idx, "p_contam_empirical_star"] = np.sum(vals * weights) / np.sum(weights)

# Classify risk
clean["contamination_risk_class"] = pd.cut(
    clean["p_contam_empirical_star"],
    bins=[-0.01, 0.25, 0.50, 0.75, 1.01],
    labels=["low", "moderate", "high", "very_high"]
)

# ---------------------------------------------------------------------
# Radial profile
# ---------------------------------------------------------------------
r = num(clean, "R_deg")
r_edges = np.nanquantile(r, np.linspace(0, 1, 5))
r_edges = np.unique(r_edges)

rad_rows = []

for i in range(len(r_edges) - 1):
    q = clean[(r >= r_edges[i]) & (r < r_edges[i + 1])].copy()
    if len(q) == 0:
        continue

    w = num(q, "weight")

    rad_rows.append({
        "bin": i + 1,
        "r_min_deg": r_edges[i],
        "r_max_deg": r_edges[i + 1],
        "Rmid_deg": np.nanmedian(num(q, "R_deg")),
        "N": len(q),
        "N_PM": int(q["pm_field_flag"].notna().sum()),
        "cmd_soft_outlier_fraction": weighted_mean(q["cmd_outlier_flag_soft"], w),
        "cmd_hard_outlier_fraction": weighted_mean(q["cmd_outlier_flag_hard"], w),
        "pm_field_fraction": weighted_mean(q["pm_field_flag"], w),
        "p_contam_CMD": weighted_mean(q["p_contam_CMD"], w),
        "p_contam_PM": weighted_mean(q["p_contam_PM"], w),
        "p_contam_empirical_star_median": np.nanmedian(q["p_contam_empirical_star"]),
        "p_contam_empirical_star_mean": np.nanmean(q["p_contam_empirical_star"]),
        "median_cmd_residual": np.nanmedian(num(q, "cmd_color_residual_DRcorr")),
        "sigma_cmd_residual": 1.4826 * np.nanmedian(
            np.abs(num(q, "cmd_color_residual_DRcorr") - np.nanmedian(num(q, "cmd_color_residual_DRcorr")))
        ),
    })

radial = pd.DataFrame(rad_rows)

# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------
risk_counts = clean["contamination_risk_class"].value_counts(dropna=False).to_dict()

summary = pd.DataFrame([{
    "N_clean": len(clean),
    "N_map_cells": len(contam_map),
    "N_reliable_cells": int(contam_map["cell_reliable"].sum()) if len(contam_map) else 0,
    "N_PM_clean": int(clean["pm_field_flag"].notna().sum()),
    "global_cmd_soft_outlier_fraction": weighted_mean(clean["cmd_outlier_flag_soft"], clean["weight"]),
    "global_cmd_hard_outlier_fraction": weighted_mean(clean["cmd_outlier_flag_hard"], clean["weight"]),
    "global_pm_field_fraction": weighted_mean(clean["pm_field_flag"], clean["weight"]),
    "median_star_contamination_probability": np.nanmedian(clean["p_contam_empirical_star"]),
    "mean_star_contamination_probability": np.nanmean(clean["p_contam_empirical_star"]),
    "map_cell_contam_median": np.nanmedian(contam_map["p_contam_empirical_cell"]) if len(contam_map) else np.nan,
    "map_cell_contam_min": np.nanmin(contam_map["p_contam_empirical_cell"]) if len(contam_map) else np.nan,
    "map_cell_contam_max": np.nanmax(contam_map["p_contam_empirical_cell"]) if len(contam_map) else np.nan,
    "risk_low": risk_counts.get("low", 0),
    "risk_moderate": risk_counts.get("moderate", 0),
    "risk_high": risk_counts.get("high", 0),
    "risk_very_high": risk_counts.get("very_high", 0),
    "interpretation": "empirical_relative_contamination_risk_map_not_absolute_control_field_probability"
}])

# Save
clean.to_csv(STAR_OUT, index=False)
contam_map.to_csv(MAP_OUT, index=False)
radial.to_csv(RADIAL_OUT, index=False)
summary.to_csv(SUMMARY_OUT, index=False)

print("Saved:")
print(STAR_OUT)
print(MAP_OUT)
print(RADIAL_OUT)
print(SUMMARY_OUT)

print("\nSummary:")
print(summary.T.to_string())

print("\nRadial profile:")
print(radial.to_string(index=False))

print("\nTop 10 highest-risk cells:")
show = contam_map.sort_values("p_contam_empirical_cell", ascending=False).head(10)
cols = [
    "cell_ix", "cell_iy", "N", "N_PM", "R_deg_median",
    "cmd_soft_outlier_fraction", "cmd_hard_outlier_fraction",
    "pm_field_fraction", "p_contam_empirical_cell",
    "sigma_cmd_residual", "cell_reliable"
]
print(show[cols].to_string(index=False))

print("\nImportant:")
print("This is an empirical relative contamination-risk map. It is not an absolute field probability unless real offset/control fields are added.")
