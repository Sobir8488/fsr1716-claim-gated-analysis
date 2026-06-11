# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:45:31 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST = OUT / "18_hst_DRcorrected_photometry_with_masses.csv"
FID = OUT / "17_hst_cmd_fiducial_sequence.csv"

STAR_OUT = OUT / "19_hst_binary_candidate_star_table.csv"
SUMMARY_OUT = OUT / "19_hst_binary_fraction_summary.csv"
RADIAL_OUT = OUT / "19_hst_binary_fraction_radial_profile.csv"

SEED = 1716
N_BOOT = 5000

# Conservative clean CMD sample
MAX_PHOT_ERR = 0.15
MIN_COMPLETENESS = 0.50
MAG_MIN = 22.5
MAG_MAX = 28.5

# Equal-mass binary brightening: -2.5 log10(2)
EQUAL_MASS_SHIFT = 0.75257499

rng = np.random.default_rng(SEED)


def num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)


def weighted_fraction(flag, weight):
    flag = np.asarray(flag, dtype=float)
    weight = np.asarray(weight, dtype=float)
    m = np.isfinite(flag) & np.isfinite(weight) & (weight > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.sum(flag[m] * weight[m]) / np.sum(weight[m]))


def bootstrap_fraction(df, flag_col, weight_col, nboot=N_BOOT):
    if len(df) == 0:
        return np.nan, np.nan, np.nan

    vals = []
    for _ in range(nboot):
        ii = rng.integers(0, len(df), len(df))
        b = df.iloc[ii]
        vals.append(weighted_fraction(b[flag_col], b[weight_col]))

    vals = np.asarray(vals)
    return (
        float(np.nanmedian(vals)),
        float(np.nanpercentile(vals, 16)),
        float(np.nanpercentile(vals, 84)),
    )


def binary_summary(df, label):
    if len(df) == 0:
        return {
            "region": label,
            "N": 0,
            "f_binary_band": np.nan,
            "f_binary_band_boot_med": np.nan,
            "f_binary_band_ci16": np.nan,
            "f_binary_band_ci84": np.nan,
            "f_red_excess": np.nan,
            "f_red_excess_boot_med": np.nan,
            "f_red_excess_ci16": np.nan,
            "f_red_excess_ci84": np.nan,
            "median_color_residual": np.nan,
            "sigma_color_residual": np.nan,
        }

    fband = weighted_fraction(df["binary_band_candidate"], df["weight"])
    fred = weighted_fraction(df["red_excess_flag"], df["weight"])

    fband_med, fband16, fband84 = bootstrap_fraction(df, "binary_band_candidate", "weight")
    fred_med, fred16, fred84 = bootstrap_fraction(df, "red_excess_flag", "weight")

    res = num(df, "cmd_residual_DR")
    med = float(np.nanmedian(res))
    sig = float(1.4826 * np.nanmedian(np.abs(res - np.nanmedian(res))))

    return {
        "region": label,
        "N": len(df),
        "f_binary_band": fband,
        "f_binary_band_boot_med": fband_med,
        "f_binary_band_ci16": fband16,
        "f_binary_band_ci84": fband84,
        "f_red_excess": fred,
        "f_red_excess_boot_med": fred_med,
        "f_red_excess_ci16": fred16,
        "f_red_excess_ci84": fred84,
        "median_color_residual": med,
        "sigma_color_residual": sig,
    }


# ---------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------
h = pd.read_csv(HST)
fid = pd.read_csv(FID)

# Fiducial colour at DR-corrected F606W
h["fid_color_DR"] = np.interp(
    num(h, "F606W_DRcorr"),
    fid["F606W_mid"],
    fid["color_median"],
    left=np.nan,
    right=np.nan,
)

# Equal-mass binary colour locus at same observed F606W.
# A binary observed at F606W=m corresponds approximately to a single-star fiducial at m+0.752.
h["fid_color_equal_mass_binary"] = np.interp(
    num(h, "F606W_DRcorr") + EQUAL_MASS_SHIFT,
    fid["F606W_mid"],
    fid["color_median"],
    left=np.nan,
    right=np.nan,
)

h["color_DR"] = num(h, "F606W_DRcorr") - num(h, "F814W_DRcorr")
h["cmd_residual_DR"] = h["color_DR"] - h["fid_color_DR"]
h["equal_mass_binary_delta_color"] = h["fid_color_equal_mass_binary"] - h["fid_color_DR"]

h["color_err"] = np.sqrt(num(h, "F606W_err")**2 + num(h, "F814W_err")**2)

# Use AST completeness from DR file if available.
if "AST_C_F606W" in h.columns:
    h["C_use"] = num(h, "AST_C_F606W")
elif "completeness_C" in h.columns:
    h["C_use"] = num(h, "completeness_C")
else:
    h["C_use"] = np.nan

h["weight"] = np.where(
    h["C_use"].notna() & (h["C_use"] > 0),
    1.0 / np.maximum(h["C_use"], 0.05),
    np.nan,
)

# Clean lower-MS sample
clean = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & (num(h, "F606W_DRcorr") > MAG_MIN)
    & (num(h, "F606W_DRcorr") < MAG_MAX)
    & (num(h, "F814W_DRcorr") > 0)
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
    & h["cmd_residual_DR"].notna()
    & h["equal_mass_binary_delta_color"].notna()
    & h["C_use"].notna()
    & (h["C_use"] >= MIN_COMPLETENESS)
    & num(h, "R_deg").notna()
].copy()

# Candidate binary band:
# redward of the single-star sequence, but not arbitrarily red.
# Lower boundary protects against ordinary photometric scatter.
clean["binary_low"] = np.maximum.reduce([
    np.full(len(clean), 0.08),
    2.5 * clean["color_err"].to_numpy(float),
    0.25 * clean["equal_mass_binary_delta_color"].to_numpy(float),
])

clean["binary_high"] = np.maximum(
    clean["equal_mass_binary_delta_color"].to_numpy(float) + 2.0 * clean["color_err"].to_numpy(float),
    clean["binary_low"].to_numpy(float) + 0.05
)

# Avoid very broad red tail being counted as binaries
clean["binary_high"] = np.minimum(clean["binary_high"], 0.80)

clean["binary_band_candidate"] = (
    (clean["cmd_residual_DR"] >= clean["binary_low"]) &
    (clean["cmd_residual_DR"] <= clean["binary_high"])
).astype(int)

# Red-excess estimator: mirror the binary-like red region to the blue side.
clean["blue_mirror_candidate"] = (
    (clean["cmd_residual_DR"] <= -clean["binary_low"]) &
    (clean["cmd_residual_DR"] >= -clean["binary_high"])
).astype(int)

# Red excess = red-band minus mirrored blue-band, clipped at zero.
# For star-level flag, we keep red flag; excess fraction is computed regionally.
clean["red_excess_flag"] = clean["binary_band_candidate"]

# ---------------------------------------------------------------------
# Regional summaries
# ---------------------------------------------------------------------
r = num(clean, "R_deg")
R50 = float(np.nanquantile(r, 0.50))
R33 = float(np.nanquantile(r, 1/3))
R67 = float(np.nanquantile(r, 2/3))

inner = clean[r <= R50].copy()
outer = clean[r > R50].copy()

third_inner = clean[r <= R33].copy()
third_middle = clean[(r > R33) & (r < R67)].copy()
third_outer = clean[r >= R67].copy()

summaries = [
    binary_summary(clean, "all"),
    binary_summary(inner, "inner_R50"),
    binary_summary(outer, "outer_R50"),
    binary_summary(third_inner, "inner_R33"),
    binary_summary(third_middle, "middle_R33_R67"),
    binary_summary(third_outer, "outer_R67"),
]

summary = pd.DataFrame(summaries)

# Region-level red-excess corrected fractions:
# f_excess = max(0, weighted red-band fraction - weighted blue-mirror fraction)
for region_name, sub in [
    ("all", clean),
    ("inner_R50", inner),
    ("outer_R50", outer),
    ("inner_R33", third_inner),
    ("middle_R33_R67", third_middle),
    ("outer_R67", third_outer),
]:
    red = weighted_fraction(sub["binary_band_candidate"], sub["weight"])
    blue = weighted_fraction(sub["blue_mirror_candidate"], sub["weight"])
    excess = max(0.0, red - blue) if np.isfinite(red) and np.isfinite(blue) else np.nan

    summary.loc[summary["region"] == region_name, "f_red_band"] = red
    summary.loc[summary["region"] == region_name, "f_blue_mirror"] = blue
    summary.loc[summary["region"] == region_name, "f_binary_excess_corrected"] = excess

# Inner-outer significance test for binary-band fraction
def permutation_inner_outer(df, rsplit, nperm=N_BOOT):
    r = num(df, "R_deg")
    inner = df[r <= rsplit].copy()
    outer = df[r > rsplit].copy()

    obs = (
        weighted_fraction(outer["binary_band_candidate"], outer["weight"])
        - weighted_fraction(inner["binary_band_candidate"], inner["weight"])
    )

    labels = np.array([0] * len(inner) + [1] * len(outer))
    data = pd.concat([inner, outer], ignore_index=True)

    vals = []

    for _ in range(nperm):
        lp = rng.permutation(labels)
        pi = data[lp == 0]
        po = data[lp == 1]

        v = (
            weighted_fraction(po["binary_band_candidate"], po["weight"])
            - weighted_fraction(pi["binary_band_candidate"], pi["weight"])
        )
        vals.append(v)

    vals = np.asarray(vals)
    p_two = (1 + np.sum(np.abs(vals) >= abs(obs))) / (len(vals) + 1)
    p_outer_gt_inner = (1 + np.sum(vals >= obs)) / (len(vals) + 1)

    return obs, p_two, p_outer_gt_inner


obs_diff, p_two, p_outer_gt_inner = permutation_inner_outer(clean, R50)

summary["R50_split_deg"] = R50
summary["R33_deg"] = R33
summary["R67_deg"] = R67
summary["outer_minus_inner_f_binary_band_R50"] = obs_diff
summary["p_two_sided_outer_inner_binary_fraction"] = p_two
summary["p_outer_greater_inner_binary_fraction"] = p_outer_gt_inner

# Radial profile in 4 equal-number bins
rad_rows = []
edges = np.nanquantile(num(clean, "R_deg"), np.linspace(0, 1, 5))
edges = np.unique(edges)

for i in range(len(edges) - 1):
    q = clean[(num(clean, "R_deg") >= edges[i]) & (num(clean, "R_deg") < edges[i+1])].copy()
    if len(q) == 0:
        continue

    red = weighted_fraction(q["binary_band_candidate"], q["weight"])
    blue = weighted_fraction(q["blue_mirror_candidate"], q["weight"])

    rad_rows.append({
        "bin": i + 1,
        "r_min_deg": edges[i],
        "r_max_deg": edges[i + 1],
        "Rmid_deg": np.nanmedian(q["R_deg"]),
        "N": len(q),
        "f_red_band": red,
        "f_blue_mirror": blue,
        "f_binary_excess_corrected": max(0.0, red - blue),
        "median_color_residual": np.nanmedian(q["cmd_residual_DR"]),
        "sigma_color_residual": 1.4826 * np.nanmedian(np.abs(q["cmd_residual_DR"] - np.nanmedian(q["cmd_residual_DR"]))),
    })

radial = pd.DataFrame(rad_rows)

clean.to_csv(STAR_OUT, index=False)
summary.to_csv(SUMMARY_OUT, index=False)
radial.to_csv(RADIAL_OUT, index=False)

print("Saved:")
print(STAR_OUT)
print(SUMMARY_OUT)
print(RADIAL_OUT)

print("\nSummary:")
print(summary.to_string(index=False))

print("\nRadial profile:")
print(radial.to_string(index=False))

print("\nInterpretation:")
print("This is a photometric binary-candidate / red-excess diagnostic, not a final true binary fraction.")