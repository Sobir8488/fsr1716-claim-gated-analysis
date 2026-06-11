# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:01:55 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST_FILE = OUT / "11_hst_mgcs_photometry_with_masses.csv"

N_BOOT = 5000
SEED = 1716

MAX_PHOT_ERR = 0.30
MAX_CMD_DISTANCE = 0.75
MIN_COMPLETENESS = 0.50

rng = np.random.default_rng(SEED)

h = pd.read_csv(HST_FILE)

def num(df, c):
    return pd.to_numeric(df[c], errors="coerce")

valid = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & (num(h, "F606W") > 0)
    & (num(h, "F814W") > 0)
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
    & num(h, "iso_mass_Msun").notna()
    & num(h, "R_deg").notna()
    & num(h, "iso_cmd_distance").notna()
    & (num(h, "iso_cmd_distance") <= MAX_CMD_DISTANCE)
    & num(h, "completeness_C").notna()
    & (num(h, "completeness_C") >= MIN_COMPLETENESS)
].copy()

valid["w"] = 1.0 / np.maximum(num(valid, "completeness_C"), 0.05)

print("Valid sample:", len(valid))
print("Mass range:", valid["iso_mass_Msun"].min(), valid["iso_mass_Msun"].max())
print("Mass baseline:", valid["iso_mass_Msun"].max() - valid["iso_mass_Msun"].min())

r50 = valid["R_deg"].median()
print("R50 split:", r50)

def fit_alpha(sub, edges):
    if len(sub) < 30:
        return np.nan

    mids = []
    dens = []
    counts = []

    for i in range(len(edges) - 1):
        m0, m1 = edges[i], edges[i + 1]
        q = sub[(sub["iso_mass_Msun"] >= m0) & (sub["iso_mass_Msun"] < m1)]

        width = m1 - m0
        if width <= 0:
            continue

        wsum = q["w"].sum()
        mids.append(0.5 * (m0 + m1))
        dens.append(wsum / width)
        counts.append(len(q))

    mids = np.asarray(mids)
    dens = np.asarray(dens)
    counts = np.asarray(counts)

    ok = np.isfinite(mids) & np.isfinite(dens) & (dens > 0) & (counts >= 3)

    if ok.sum() < 3:
        return np.nan

    alpha, intercept = np.polyfit(np.log10(mids[ok]), np.log10(dens[ok]), 1)
    return float(alpha)

mass_min = valid["iso_mass_Msun"].min()
mass_max = valid["iso_mass_Msun"].max()
edges = np.linspace(mass_min, mass_max, 7)

inner = valid[valid["R_deg"] <= r50].copy()
outer = valid[valid["R_deg"] > r50].copy()

alpha_inner = fit_alpha(inner, edges)
alpha_outer = fit_alpha(outer, edges)
delta_alpha = alpha_outer - alpha_inner
alpha_all = fit_alpha(valid, edges)

print("\nObserved:")
print("alpha_inner =", alpha_inner)
print("alpha_outer =", alpha_outer)
print("alpha_all   =", alpha_all)
print("delta_alpha =", delta_alpha)

boot_rows = []

for b in range(N_BOOT):
    bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
    bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

    ai = fit_alpha(bi, edges)
    ao = fit_alpha(bo, edges)
    da = ao - ai if np.isfinite(ai) and np.isfinite(ao) else np.nan

    boot_rows.append({
        "alpha_inner": ai,
        "alpha_outer": ao,
        "delta_alpha": da,
    })

boot = pd.DataFrame(boot_rows).dropna()

print("\nBootstrap:")
for c in ["alpha_inner", "alpha_outer", "delta_alpha"]:
    x = boot[c].to_numpy()
    print(c)
    print(" median =", np.nanmedian(x))
    print(" 16-84  =", np.nanpercentile(x, [16, 84]))
    print(" 2.5-97.5 =", np.nanpercentile(x, [2.5, 97.5]))

# Permutation/null test: shuffle radial labels while preserving masses/weights
perm_delta = []

labels = np.array([0] * len(inner) + [1] * len(outer))
data = valid.copy().reset_index(drop=True)

for b in range(N_BOOT):
    lp = rng.permutation(labels)

    pi = data[lp == 0]
    po = data[lp == 1]

    ai = fit_alpha(pi, edges)
    ao = fit_alpha(po, edges)

    if np.isfinite(ai) and np.isfinite(ao):
        perm_delta.append(ao - ai)

perm_delta = np.asarray(perm_delta)

p_two = (1 + np.sum(np.abs(perm_delta) >= abs(delta_alpha))) / (len(perm_delta) + 1)
p_one = (1 + np.sum(perm_delta <= delta_alpha)) / (len(perm_delta) + 1)

print("\nPermutation test:")
print("N_perm =", len(perm_delta))
print("p_two_sided =", p_two)
print("p_one_sided_outer_more_negative =", p_one)

out_boot = OUT / "14_hst_mf_gradient_bootstrap.csv"
boot.to_csv(out_boot, index=False)

out_summary = OUT / "14_hst_mf_gradient_significance_summary.csv"
summary = pd.DataFrame([{
    "N_valid": len(valid),
    "N_inner": len(inner),
    "N_outer": len(outer),
    "mass_min_Msun": mass_min,
    "mass_max_Msun": mass_max,
    "mass_baseline_Msun": mass_max - mass_min,
    "alpha_inner": alpha_inner,
    "alpha_outer": alpha_outer,
    "alpha_all": alpha_all,
    "delta_alpha_outer_minus_inner": delta_alpha,
    "delta_alpha_boot_median": np.nanmedian(boot["delta_alpha"]),
    "delta_alpha_ci16": np.nanpercentile(boot["delta_alpha"], 16),
    "delta_alpha_ci84": np.nanpercentile(boot["delta_alpha"], 84),
    "delta_alpha_ci025": np.nanpercentile(boot["delta_alpha"], 2.5),
    "delta_alpha_ci975": np.nanpercentile(boot["delta_alpha"], 97.5),
    "p_two_sided_permutation": p_two,
    "p_one_sided_outer_more_negative": p_one,
    "interpretation": (
        "significant_mass_function_gradient_candidate"
        if p_two < 0.05 and np.nanpercentile(boot["delta_alpha"], 97.5) < 0
        else "not_significant_or_needs_robustness"
    )
}])

summary.to_csv(out_summary, index=False)

print("\nSaved:")
print(out_boot)
print(out_summary)
print(summary.T.to_string())