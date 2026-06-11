# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 19:10:42 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

STAR = OUT / "20_hst_field_contamination_star_table.csv"

MEMBER_OUT = OUT / "22_hst_gaiahst_empirical_membership_table.csv"
MF_OUT = OUT / "22_hst_gaiahst_membership_controlled_MF.csv"
BOOT_OUT = OUT / "22_hst_gaiahst_membership_controlled_bootstrap.csv"
MEDIAN_OUT = OUT / "22_hst_gaiahst_membership_median_mass_test.csv"

N_BOOT = 5000
SEED = 1716

MAX_PHOT_ERR = 0.30
MAX_CMD_DISTANCE = 0.75
MIN_COMPLETENESS = 0.50

rng = np.random.default_rng(SEED)


def num(df, c):
    if c not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[c], errors="coerce")


def clip01(x):
    return np.clip(x, 0.001, 0.999)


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


def weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if m.sum() == 0:
        return np.nan

    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def fit_alpha_fixed_edges(sub, edges, weight_col):
    if len(sub) < 30:
        return np.nan

    mids = []
    dens = []
    counts = []

    for i in range(len(edges) - 1):
        m0, m1 = edges[i], edges[i + 1]

        q = sub[
            (num(sub, "mass_use") >= m0)
            & (num(sub, "mass_use") < m1)
        ]

        width = m1 - m0
        if width <= 0:
            continue

        mids.append(0.5 * (m0 + m1))
        dens.append(num(q, weight_col).sum() / width)
        counts.append(len(q))

    mids = np.asarray(mids, dtype=float)
    dens = np.asarray(dens, dtype=float)
    counts = np.asarray(counts, dtype=float)

    ok = (
        np.isfinite(mids)
        & np.isfinite(dens)
        & (dens > 0)
        & (counts >= 3)
    )

    if ok.sum() < 3:
        return np.nan

    alpha, intercept = np.polyfit(np.log10(mids[ok]), np.log10(dens[ok]), 1)
    return float(alpha)


def run_mf_case(df, label, weight_col, edges):
    if len(df) < 100:
        return None, pd.DataFrame(), None

    r50 = float(num(df, "R_deg").median())
    inner = df[num(df, "R_deg") <= r50].copy()
    outer = df[num(df, "R_deg") > r50].copy()

    ai = fit_alpha_fixed_edges(inner, edges, weight_col)
    ao = fit_alpha_fixed_edges(outer, edges, weight_col)
    aa = fit_alpha_fixed_edges(df, edges, weight_col)

    delta = ao - ai if np.isfinite(ai) and np.isfinite(ao) else np.nan

    boot_rows = []

    if np.isfinite(delta):
        for _ in range(N_BOOT):
            bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
            bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

            aib = fit_alpha_fixed_edges(bi, edges, weight_col)
            aob = fit_alpha_fixed_edges(bo, edges, weight_col)

            if np.isfinite(aib) and np.isfinite(aob):
                boot_rows.append({
                    "case": label,
                    "alpha_inner": aib,
                    "alpha_outer": aob,
                    "delta_alpha": aob - aib
                })

    boot = pd.DataFrame(boot_rows)

    perm = []

    if np.isfinite(delta):
        labels = np.array([0] * len(inner) + [1] * len(outer))
        data = pd.concat([inner, outer], ignore_index=True)

        for _ in range(N_BOOT):
            lp = rng.permutation(labels)

            pi = data[lp == 0]
            po = data[lp == 1]

            aip = fit_alpha_fixed_edges(pi, edges, weight_col)
            aop = fit_alpha_fixed_edges(po, edges, weight_col)

            if np.isfinite(aip) and np.isfinite(aop):
                perm.append(aop - aip)

    perm = np.asarray(perm, dtype=float)

    p_two = (
        (1 + np.sum(np.abs(perm) >= abs(delta))) / (len(perm) + 1)
        if len(perm) and np.isfinite(delta) else np.nan
    )

    p_one = (
        (1 + np.sum(perm <= delta)) / (len(perm) + 1)
        if len(perm) and np.isfinite(delta) else np.nan
    )

    if len(boot):
        ci025 = float(boot["delta_alpha"].quantile(0.025))
        ci975 = float(boot["delta_alpha"].quantile(0.975))
        boot_med = float(boot["delta_alpha"].median())
    else:
        ci025 = np.nan
        ci975 = np.nan
        boot_med = np.nan

    summary = {
        "case": label,
        "N": len(df),
        "N_inner": len(inner),
        "N_outer": len(outer),
        "R50_deg": r50,
        "mass_min_Msun": float(num(df, "mass_use").min()),
        "mass_max_Msun": float(num(df, "mass_use").max()),
        "mass_baseline_Msun": float(num(df, "mass_use").max() - num(df, "mass_use").min()),
        "median_P_mem": float(num(df, "P_mem_empirical").median()),
        "mean_P_mem": float(num(df, "P_mem_empirical").mean()),
        "median_p_contam": float(num(df, "p_contam_empirical_star").median()),
        "weight_col": weight_col,
        "alpha_inner": ai,
        "alpha_outer": ao,
        "alpha_all": aa,
        "delta_alpha_outer_minus_inner": delta,
        "delta_alpha_boot_median": boot_med,
        "delta_alpha_ci025": ci025,
        "delta_alpha_ci975": ci975,
        "p_two_sided_permutation": p_two,
        "p_one_sided_outer_more_negative": p_one,
        "interpretation": (
            "significant_negative_gradient"
            if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.05 and np.isfinite(ci975) and ci975 < 0
            else "marginal_negative_gradient"
            if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.10
            else "negative_but_not_significant"
            if np.isfinite(delta) and delta < 0
            else "non_negative_or_failed"
        )
    }

    return summary, boot, (inner, outer)


def median_mass_case(df, label, weight_col):
    if len(df) < 100:
        return None

    r50 = float(num(df, "R_deg").median())
    inner = df[num(df, "R_deg") <= r50].copy()
    outer = df[num(df, "R_deg") > r50].copy()

    mi = weighted_median(num(inner, "mass_use"), num(inner, weight_col))
    mo = weighted_median(num(outer, "mass_use"), num(outer, weight_col))
    delta = mo - mi

    boot_delta = []

    for _ in range(N_BOOT):
        bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
        bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

        mib = weighted_median(num(bi, "mass_use"), num(bi, weight_col))
        mob = weighted_median(num(bo, "mass_use"), num(bo, weight_col))

        if np.isfinite(mib) and np.isfinite(mob):
            boot_delta.append(mob - mib)

    boot_delta = np.asarray(boot_delta, dtype=float)

    labels = np.array([0] * len(inner) + [1] * len(outer))
    data = pd.concat([inner, outer], ignore_index=True)
    perm = []

    for _ in range(N_BOOT):
        lp = rng.permutation(labels)

        pi = data[lp == 0]
        po = data[lp == 1]

        mip = weighted_median(num(pi, "mass_use"), num(pi, weight_col))
        mop = weighted_median(num(po, "mass_use"), num(po, weight_col))

        if np.isfinite(mip) and np.isfinite(mop):
            perm.append(mop - mip)

    perm = np.asarray(perm, dtype=float)

    p_two = (
        (1 + np.sum(np.abs(perm) >= abs(delta))) / (len(perm) + 1)
        if len(perm) and np.isfinite(delta) else np.nan
    )

    p_one_outer_lower_mass = (
        (1 + np.sum(perm <= delta)) / (len(perm) + 1)
        if len(perm) and np.isfinite(delta) else np.nan
    )

    return {
        "case": label,
        "N": len(df),
        "N_inner": len(inner),
        "N_outer": len(outer),
        "weight_col": weight_col,
        "median_mass_inner": mi,
        "median_mass_outer": mo,
        "delta_median_mass_outer_minus_inner": delta,
        "delta_boot_median": float(np.nanmedian(boot_delta)) if len(boot_delta) else np.nan,
        "delta_ci025": float(np.nanpercentile(boot_delta, 2.5)) if len(boot_delta) else np.nan,
        "delta_ci975": float(np.nanpercentile(boot_delta, 97.5)) if len(boot_delta) else np.nan,
        "p_two_sided_permutation": p_two,
        "p_one_sided_outer_lower_mass": p_one_outer_lower_mass,
        "interpretation": (
            "significant_outer_lower_median_mass"
            if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.05
            else "not_significant"
        )
    }


# ---------------------------------------------------------------------
# Load and build empirical membership score
# ---------------------------------------------------------------------
h = pd.read_csv(STAR)

# Mass column
if "iso_mass_Msun_DR" in h.columns:
    h["mass_use"] = num(h, "iso_mass_Msun_DR")
elif "iso_mass_Msun" in h.columns:
    h["mass_use"] = num(h, "iso_mass_Msun")
else:
    h["mass_use"] = np.nan

# AST weight
if "weight_AST" not in h.columns:
    if "AST_C_F606W" in h.columns:
        h["weight_AST"] = 1.0 / np.maximum(num(h, "AST_C_F606W"), 0.05)
    elif "C_use" in h.columns:
        h["weight_AST"] = 1.0 / np.maximum(num(h, "C_use"), 0.05)
    elif "completeness_C" in h.columns:
        h["weight_AST"] = 1.0 / np.maximum(num(h, "completeness_C"), 0.05)
    else:
        h["weight_AST"] = np.nan

# CMD membership score
resid_col = "cmd_color_residual_DRcorr" if "cmd_color_residual_DRcorr" in h.columns else "cmd_residual_DR"
cmd_sigma = robust_sigma(num(h, resid_col))
if not np.isfinite(cmd_sigma) or cmd_sigma <= 0:
    cmd_sigma = 0.15

h["P_CMD"] = np.exp(-0.5 * (num(h, resid_col) / cmd_sigma) ** 2)

# Radial membership score: high near centre, lower outward
R = num(h, "R_deg")
R50 = np.nanmedian(R)
h["P_radial"] = 1.0 / (1.0 + (R / R50) ** 2)

# PM membership score
if "pm_D" in h.columns:
    h["P_PM"] = np.exp(-0.5 * (num(h, "pm_D") / 3.0) ** 2)
else:
    h["P_PM"] = np.nan

# Inverse contamination score
h["P_not_contam"] = 1.0 - num(h, "p_contam_empirical_star")
h["P_not_contam"] = clip01(h["P_not_contam"])

# Weighted empirical membership score.
# PM is used only when available.
P_list = []
for idx, row in h.iterrows():
    vals = []
    weights = []

    if np.isfinite(row["P_not_contam"]):
        vals.append(row["P_not_contam"])
        weights.append(0.40)

    if np.isfinite(row["P_CMD"]):
        vals.append(row["P_CMD"])
        weights.append(0.25)

    if np.isfinite(row["P_radial"]):
        vals.append(row["P_radial"])
        weights.append(0.20)

    if np.isfinite(row["P_PM"]):
        vals.append(row["P_PM"])
        weights.append(0.15)

    if vals:
        vals = np.asarray(vals, dtype=float)
        weights = np.asarray(weights, dtype=float)
        P_list.append(float(np.sum(vals * weights) / np.sum(weights)))
    else:
        P_list.append(np.nan)

h["P_mem_empirical"] = clip01(np.asarray(P_list))

h["weight_member_AST"] = h["weight_AST"] * h["P_mem_empirical"]
h["weight_member_contam"] = h["weight_AST"] * h["P_mem_empirical"] * h["P_not_contam"]

# Valid lower-MS MF sample
C_col = "AST_C_F606W" if "AST_C_F606W" in h.columns else "C_use"

valid = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & num(h, "mass_use").notna()
    & num(h, "R_deg").notna()
    & num(h, C_col).notna()
    & (num(h, C_col) >= MIN_COMPLETENESS)
    & num(h, "P_mem_empirical").notna()
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
].copy()

if "iso_cmd_distance_DR" in valid.columns:
    valid = valid[num(valid, "iso_cmd_distance_DR") <= MAX_CMD_DISTANCE].copy()
elif "iso_cmd_distance" in valid.columns:
    valid = valid[num(valid, "iso_cmd_distance") <= MAX_CMD_DISTANCE].copy()

# Science mass edges fixed to avoid artificial adaptive-bin slope explosion
edges = np.array([0.54, 0.58, 0.62, 0.66, 0.70, 0.75])

print("Valid membership MF sample:", len(valid))
print("P_mem summary:")
print(num(valid, "P_mem_empirical").describe())
print("Mass baseline:", num(valid, "mass_use").max() - num(valid, "mass_use").min())

cases = [
    ("all_valid_AST_weight", valid, "weight_AST"),
    ("all_valid_member_weight", valid, "weight_member_AST"),
    ("all_valid_member_contam_weight", valid, "weight_member_contam"),
    ("Pmem_gt_0p25", valid[num(valid, "P_mem_empirical") > 0.25].copy(), "weight_AST"),
    ("Pmem_gt_0p40", valid[num(valid, "P_mem_empirical") > 0.40].copy(), "weight_AST"),
    ("Pmem_gt_0p50", valid[num(valid, "P_mem_empirical") > 0.50].copy(), "weight_AST"),
]

mf_rows = []
boot_frames = []
median_rows = []

for label, df, wcol in cases:
    print("\nRunning:", label, "N=", len(df), "weight=", wcol)

    s, b, _ = run_mf_case(df, label, wcol, edges)
    if s is not None:
        mf_rows.append(s)
    if b is not None and len(b):
        boot_frames.append(b)

    ms = median_mass_case(df, label, wcol)
    if ms is not None:
        median_rows.append(ms)

mf_summary = pd.DataFrame(mf_rows)
boot_all = pd.concat(boot_frames, ignore_index=True) if boot_frames else pd.DataFrame()
median_summary = pd.DataFrame(median_rows)

h.to_csv(MEMBER_OUT, index=False)
mf_summary.to_csv(MF_OUT, index=False)
boot_all.to_csv(BOOT_OUT, index=False)
median_summary.to_csv(MEDIAN_OUT, index=False)

print("\nSaved:")
print(MEMBER_OUT)
print(MF_OUT)
print(BOOT_OUT)
print(MEDIAN_OUT)

print("\nMF summary:")
print(mf_summary.to_string(index=False))

print("\nMedian-mass summary:")
print(median_summary.to_string(index=False))