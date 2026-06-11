# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 19:02:14 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

STAR = OUT / "20_hst_field_contamination_star_table.csv"

OUT_SUMMARY = OUT / "21b_contamination_controlled_MF_summary_adaptive.csv"
OUT_BOOT = OUT / "21b_contamination_controlled_MF_bootstrap_adaptive.csv"
OUT_DIAG = OUT / "21b_contamination_controlled_MF_bin_diagnostics.csv"

N_BOOT = 5000
SEED = 1716

MAX_CMD_DISTANCE = 0.75
MIN_COMPLETENESS = 0.50
MAX_PHOT_ERR = 0.30

MIN_N_CASE = 80
MIN_MASS_BASELINE = 0.10
MIN_COUNT_PER_BIN = 2

rng = np.random.default_rng(SEED)


def num(df, c):
    if c not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[c], errors="coerce")


def make_quantile_edges(mass, n_bins=6):
    mass = pd.to_numeric(mass, errors="coerce")
    mass = mass[np.isfinite(mass)]
    if len(mass) < 30:
        return None

    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(mass, qs)
    edges = np.unique(edges)

    if len(edges) < 4:
        return None

    # Kichik epsilon: max mass ham oxirgi binga tushishi uchun
    edges[-1] = edges[-1] + 1e-9
    return edges


def bin_diagnostics(sub, edges, weight_col, label):
    rows = []
    for i in range(len(edges) - 1):
        m0, m1 = edges[i], edges[i + 1]
        q = sub[(num(sub, "mass_use") >= m0) & (num(sub, "mass_use") < m1)]
        rows.append({
            "case": label,
            "bin": i + 1,
            "m0": m0,
            "m1": m1,
            "N": len(q),
            "weight_sum": num(q, weight_col).sum()
        })
    return rows


def fit_alpha(sub, edges, weight_col):
    if len(sub) < 30 or edges is None or len(edges) < 4:
        return np.nan

    mids = []
    dens = []
    counts = []

    for i in range(len(edges) - 1):
        m0, m1 = edges[i], edges[i + 1]
        q = sub[(num(sub, "mass_use") >= m0) & (num(sub, "mass_use") < m1)]

        width = m1 - m0
        if width <= 0:
            continue

        wsum = num(q, weight_col).sum()

        mids.append(0.5 * (m0 + m1))
        dens.append(wsum / width)
        counts.append(len(q))

    mids = np.asarray(mids, dtype=float)
    dens = np.asarray(dens, dtype=float)
    counts = np.asarray(counts, dtype=float)

    ok = (
        np.isfinite(mids)
        & np.isfinite(dens)
        & (dens > 0)
        & (counts >= MIN_COUNT_PER_BIN)
    )

    if ok.sum() < 3:
        return np.nan

    alpha, intercept = np.polyfit(np.log10(mids[ok]), np.log10(dens[ok]), 1)
    return float(alpha)


def run_case(df, label, weight_col="weight_AST", n_bins=6):
    if len(df) < MIN_N_CASE:
        return None, pd.DataFrame(), []

    mass_min = float(num(df, "mass_use").min())
    mass_max = float(num(df, "mass_use").max())
    mass_baseline = mass_max - mass_min

    if not np.isfinite(mass_baseline) or mass_baseline < MIN_MASS_BASELINE:
        return {
            "case": label,
            "N": len(df),
            "N_inner": np.nan,
            "N_outer": np.nan,
            "R50_deg": np.nan,
            "mass_min_Msun": mass_min,
            "mass_max_Msun": mass_max,
            "mass_baseline_Msun": mass_baseline,
            "median_p_contam": float(num(df, "p_contam_empirical_star").median()),
            "mean_p_contam": float(num(df, "p_contam_empirical_star").mean()),
            "weight_col": weight_col,
            "alpha_inner": np.nan,
            "alpha_outer": np.nan,
            "alpha_all": np.nan,
            "delta_alpha_outer_minus_inner": np.nan,
            "delta_alpha_boot_median": np.nan,
            "delta_alpha_ci025": np.nan,
            "delta_alpha_ci975": np.nan,
            "p_two_sided_permutation": np.nan,
            "p_one_sided_outer_more_negative": np.nan,
            "interpretation": "insufficient_mass_baseline"
        }, pd.DataFrame(), []

    edges = make_quantile_edges(num(df, "mass_use"), n_bins=n_bins)

    if edges is None:
        return None, pd.DataFrame(), []

    r50 = float(num(df, "R_deg").median())
    inner = df[num(df, "R_deg") <= r50].copy()
    outer = df[num(df, "R_deg") > r50].copy()

    ai = fit_alpha(inner, edges, weight_col)
    ao = fit_alpha(outer, edges, weight_col)
    aa = fit_alpha(df, edges, weight_col)
    delta = ao - ai if np.isfinite(ai) and np.isfinite(ao) else np.nan

    diag_rows = []
    diag_rows += bin_diagnostics(inner, edges, weight_col, label + "_inner")
    diag_rows += bin_diagnostics(outer, edges, weight_col, label + "_outer")
    diag_rows += bin_diagnostics(df, edges, weight_col, label + "_all")

    boot_rows = []

    if np.isfinite(delta):
        for _ in range(N_BOOT):
            bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
            bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

            aib = fit_alpha(bi, edges, weight_col)
            aob = fit_alpha(bo, edges, weight_col)

            if np.isfinite(aib) and np.isfinite(aob):
                boot_rows.append({
                    "case": label,
                    "alpha_inner": aib,
                    "alpha_outer": aob,
                    "delta_alpha": aob - aib,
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

            aip = fit_alpha(pi, edges, weight_col)
            aop = fit_alpha(po, edges, weight_col)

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

    if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.05 and np.isfinite(ci975) and ci975 < 0:
        interpretation = "significant_negative_gradient"
    elif np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.10:
        interpretation = "marginal_negative_gradient"
    elif np.isfinite(delta) and delta < 0:
        interpretation = "negative_but_not_significant"
    elif np.isfinite(delta) and delta >= 0:
        interpretation = "non_negative_or_opposite_gradient"
    else:
        interpretation = "failed_fit"

    summary = {
        "case": label,
        "N": len(df),
        "N_inner": len(inner),
        "N_outer": len(outer),
        "R50_deg": r50,
        "mass_min_Msun": mass_min,
        "mass_max_Msun": mass_max,
        "mass_baseline_Msun": mass_baseline,
        "median_p_contam": float(num(df, "p_contam_empirical_star").median()),
        "mean_p_contam": float(num(df, "p_contam_empirical_star").mean()),
        "weight_col": weight_col,
        "n_mass_bins_requested": n_bins,
        "n_mass_bins_effective": len(edges) - 1,
        "alpha_inner": ai,
        "alpha_outer": ao,
        "alpha_all": aa,
        "delta_alpha_outer_minus_inner": delta,
        "delta_alpha_boot_median": boot_med,
        "delta_alpha_ci025": ci025,
        "delta_alpha_ci975": ci975,
        "p_two_sided_permutation": p_two,
        "p_one_sided_outer_more_negative": p_one,
        "interpretation": interpretation
    }

    return summary, boot, diag_rows


# ---------------------------------------------------------------------
# Load and build valid samples
# ---------------------------------------------------------------------
h = pd.read_csv(STAR)

# Mass column priority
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

h["weight_contam_corrected"] = h["weight_AST"] * np.maximum(
    1.0 - num(h, "p_contam_empirical_star"), 0.0
)

if "AST_C_F606W" in h.columns:
    C = num(h, "AST_C_F606W")
elif "C_use" in h.columns:
    C = num(h, "C_use")
elif "completeness_C" in h.columns:
    C = num(h, "completeness_C")
else:
    C = pd.Series(np.nan, index=h.index)

valid = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & num(h, "mass_use").notna()
    & num(h, "R_deg").notna()
    & C.notna()
    & (C >= MIN_COMPLETENESS)
    & num(h, "p_contam_empirical_star").notna()
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
].copy()

if "iso_cmd_distance_DR" in valid.columns:
    valid = valid[num(valid, "iso_cmd_distance_DR") <= MAX_CMD_DISTANCE].copy()
elif "iso_cmd_distance" in valid.columns:
    valid = valid[num(valid, "iso_cmd_distance") <= MAX_CMD_DISTANCE].copy()

print("Base valid sample:", len(valid))
print("Mass range:", valid["mass_use"].min(), valid["mass_use"].max())
print("Mass baseline:", valid["mass_use"].max() - valid["mass_use"].min())
print("p_contam summary:")
print(num(valid, "p_contam_empirical_star").describe())

cases = [
    ("all_valid_AST_weight", valid, "weight_AST"),
    ("all_valid_contam_weight", valid, "weight_contam_corrected"),
    ("p_lt_0p75_AST_weight", valid[num(valid, "p_contam_empirical_star") < 0.75].copy(), "weight_AST"),
    ("p_lt_0p85_AST_weight", valid[num(valid, "p_contam_empirical_star") < 0.85].copy(), "weight_AST"),
    ("p_lt_0p90_AST_weight", valid[num(valid, "p_contam_empirical_star") < 0.90].copy(), "weight_AST"),
    ("p_lt_0p50_AST_weight", valid[num(valid, "p_contam_empirical_star") < 0.50].copy(), "weight_AST"),
]

summaries = []
boots = []
diagnostics = []

for label, df, wcol in cases:
    print("\nRunning case:", label, "N=", len(df), "weight=", wcol)

    s, b, d = run_case(df, label, weight_col=wcol, n_bins=6)

    if s is not None:
        summaries.append(s)
    if b is not None and len(b):
        boots.append(b)
    if d:
        diagnostics.extend(d)

summary = pd.DataFrame(summaries)
boot_all = pd.concat(boots, ignore_index=True) if boots else pd.DataFrame()
diag = pd.DataFrame(diagnostics)

summary.to_csv(OUT_SUMMARY, index=False)
boot_all.to_csv(OUT_BOOT, index=False)
diag.to_csv(OUT_DIAG, index=False)

print("\nSaved:")
print(OUT_SUMMARY)
print(OUT_BOOT)
print(OUT_DIAG)

print("\nSummary:")
print(summary.to_string(index=False))

print("\nBin diagnostics head:")
print(diag.head(30).to_string(index=False))