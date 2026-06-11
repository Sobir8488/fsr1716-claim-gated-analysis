# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:41:36 2026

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

HST_DR = OUT / "17_hst_photometry_with_DR_diagnostics.csv"
ISO = ROOT / "isochrones" / "FSR1716_MIST_F606W_F814W.csv"
AST_GRID = ROOT / "FSR_1716_completeness_grid.csv"
PARAMS = ROOT / "FSR_1716_literature_params.csv"

OUT_MASS = OUT / "18_hst_DRcorrected_photometry_with_masses.csv"
OUT_GATE = OUT / "18_hst_DRcorrected_mass_function_gate.csv"
OUT_MF = OUT / "18_hst_DRcorrected_mass_function_slopes.csv"
OUT_SIG = OUT / "18_hst_DRcorrected_MF_significance.csv"

N_BOOT = 5000
SEED = 1716

MAX_PHOT_ERR = 0.30
MAX_CMD_DISTANCE = 0.75
MIN_COMPLETENESS = 0.50
MIN_N_VALID = 500
MIN_MASS_BASELINE = 0.15

XREF = 5000.0
YREF = 5000.0
SCALE_MAS_PIX = 40.0
SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

rng = np.random.default_rng(SEED)


def num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)


def match_iso(stars, iso):
    sx = num(stars, "F606W_abs_DR")
    sy = num(stars, "F606W_minus_F814W_0_DR")

    ix = num(iso, "F606W")
    iy = num(iso, "F606W") - num(iso, "F814W")
    im = num(iso, "mass")

    mi = ix.notna() & iy.notna() & im.notna()
    ms = sx.notna() & sy.notna()

    out = stars.copy()
    out["iso_mass_Msun_DR"] = np.nan
    out["iso_cmd_distance_DR"] = np.nan

    pts = np.vstack([ix[mi], iy[mi]]).T
    q = np.vstack([sx[ms], sy[ms]]).T

    if len(pts) == 0 or len(q) == 0:
        return out

    if cKDTree is not None:
        tree = cKDTree(pts)
        dist, idx = tree.query(q, k=1)
    else:
        dist = []
        idx = []
        for qq in q:
            d = np.sum((pts - qq) ** 2, axis=1)
            ii = int(np.argmin(d))
            idx.append(ii)
            dist.append(np.sqrt(d[ii]))
        dist = np.asarray(dist)
        idx = np.asarray(idx)

    out.loc[ms, "iso_mass_Msun_DR"] = im[mi].to_numpy()[idx]
    out.loc[ms, "iso_cmd_distance_DR"] = dist
    return out


def attach_ast_completeness(h):
    ast = pd.read_csv(AST_GRID)
    ast606 = ast[ast["filter"].astype(str).str.upper() == "F606W"].copy()

    h = h.copy()
    h["R_deg"] = np.sqrt((num(h, "x") - XREF) ** 2 + (num(h, "y") - YREF) ** 2) * SCALE_DEG_PIX
    h["AST_C_F606W"] = np.nan
    h["AST_Cgood_F606W"] = np.nan

    for _, g in ast606.iterrows():
        m = (
            (h["R_deg"] >= g["r_min_deg"]) &
            (h["R_deg"] <  g["r_max_deg"]) &
            (num(h, "F606W") >= g["mag_min"]) &
            (num(h, "F606W") <  g["mag_max"])
        )
        h.loc[m, "AST_C_F606W"] = g["C"]
        if "C_good" in g.index:
            h.loc[m, "AST_Cgood_F606W"] = g["C_good"]

    h["weight_AST"] = np.where(
        h["AST_C_F606W"].notna() & (h["AST_C_F606W"] > 0),
        1.0 / np.maximum(h["AST_C_F606W"], 0.05),
        np.nan
    )
    return h


def fit_alpha(sub, edges):
    if len(sub) < 30:
        return np.nan

    mids, dens, counts = [], [], []

    for i in range(len(edges) - 1):
        m0, m1 = edges[i], edges[i + 1]
        q = sub[(sub["iso_mass_Msun_DR"] >= m0) & (sub["iso_mass_Msun_DR"] < m1)]
        width = m1 - m0

        if width <= 0:
            continue

        mids.append(0.5 * (m0 + m1))
        dens.append(q["weight_AST"].sum() / width)
        counts.append(len(q))

    mids = np.asarray(mids)
    dens = np.asarray(dens)
    counts = np.asarray(counts)

    ok = np.isfinite(mids) & np.isfinite(dens) & (dens > 0) & (counts >= 3)

    if ok.sum() < 3:
        return np.nan

    alpha, intercept = np.polyfit(np.log10(mids[ok]), np.log10(dens[ok]), 1)
    return float(alpha)


def bootstrap_permutation(valid, edges):
    r50 = valid["R_deg"].median()
    inner = valid[valid["R_deg"] <= r50].copy()
    outer = valid[valid["R_deg"] > r50].copy()

    ai = fit_alpha(inner, edges)
    ao = fit_alpha(outer, edges)
    aa = fit_alpha(valid, edges)
    da = ao - ai

    boot = []

    for _ in range(N_BOOT):
        bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
        bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

        aib = fit_alpha(bi, edges)
        aob = fit_alpha(bo, edges)

        if np.isfinite(aib) and np.isfinite(aob):
            boot.append(aob - aib)

    boot = np.asarray(boot)

    labels = np.array([0] * len(inner) + [1] * len(outer))
    data = pd.concat([inner, outer], ignore_index=True)
    perm = []

    for _ in range(N_BOOT):
        lp = rng.permutation(labels)
        pi = data[lp == 0]
        po = data[lp == 1]

        aip = fit_alpha(pi, edges)
        aop = fit_alpha(po, edges)

        if np.isfinite(aip) and np.isfinite(aop):
            perm.append(aop - aip)

    perm = np.asarray(perm)

    p_two = (1 + np.sum(np.abs(perm) >= abs(da))) / (len(perm) + 1) if len(perm) else np.nan
    p_one = (1 + np.sum(perm <= da)) / (len(perm) + 1) if len(perm) else np.nan

    return inner, outer, {
        "alpha_inner_DR": ai,
        "alpha_outer_DR": ao,
        "alpha_all_DR": aa,
        "delta_alpha_outer_minus_inner_DR": da,
        "delta_alpha_boot_median_DR": np.nanmedian(boot),
        "delta_alpha_ci025_DR": np.nanpercentile(boot, 2.5),
        "delta_alpha_ci975_DR": np.nanpercentile(boot, 97.5),
        "p_two_sided_permutation_DR": p_two,
        "p_one_sided_outer_more_negative_DR": p_one,
    }


# Load
h = pd.read_csv(HST_DR)
iso = pd.read_csv(ISO)
params = pd.read_csv(PARAMS).iloc[0].to_dict()

D_kpc = float(params.get("distance_kpc", 7.5))
DM = 5.0 * np.log10(D_kpc * 1000.0 / 10.0)

ebv = float(params.get("ebv", np.nan))
A606 = float(params.get("A_F606W", np.nan)) if "A_F606W" in params else np.nan
A814 = float(params.get("A_F814W", np.nan)) if "A_F814W" in params else np.nan

if not np.isfinite(A606):
    A606 = 2.87 * ebv
if not np.isfinite(A814):
    A814 = 1.84 * ebv

# DR-corrected CMD coordinates
h["F606W_abs_DR"] = num(h, "F606W_DRcorr") - DM - A606
h["F606W_minus_F814W_0_DR"] = num(h, "color_DRcorr") - (A606 - A814)

h = match_iso(h, iso)
h = attach_ast_completeness(h)

valid = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False) &
    (num(h, "F606W") > 0) &
    (num(h, "F814W") > 0) &
    (num(h, "F606W_err") > 0) &
    (num(h, "F814W_err") > 0) &
    (num(h, "F606W_err") < MAX_PHOT_ERR) &
    (num(h, "F814W_err") < MAX_PHOT_ERR) &
    num(h, "iso_mass_Msun_DR").notna() &
    num(h, "iso_cmd_distance_DR").notna() &
    (num(h, "iso_cmd_distance_DR") <= MAX_CMD_DISTANCE) &
    h["AST_C_F606W"].notna() &
    (h["AST_C_F606W"] >= MIN_COMPLETENESS)
].copy()

valid["weight_AST"] = 1.0 / np.maximum(valid["AST_C_F606W"], 0.05)

mass_min = valid["iso_mass_Msun_DR"].min()
mass_max = valid["iso_mass_Msun_DR"].max()
mass_baseline = mass_max - mass_min

edges = np.linspace(mass_min, mass_max, 7)

inner, outer, sig = bootstrap_permutation(valid, edges)

ready = (
    len(valid) >= MIN_N_VALID and
    mass_baseline >= MIN_MASS_BASELINE and
    valid["AST_C_F606W"].min() >= MIN_COMPLETENESS
)

mf = pd.DataFrame([
    {
        "region": "inner",
        "N": len(inner),
        "mass_min": inner["iso_mass_Msun_DR"].min(),
        "mass_max": inner["iso_mass_Msun_DR"].max(),
        "completeness_min": inner["AST_C_F606W"].min(),
        "alpha_MF_DR": sig["alpha_inner_DR"]
    },
    {
        "region": "outer",
        "N": len(outer),
        "mass_min": outer["iso_mass_Msun_DR"].min(),
        "mass_max": outer["iso_mass_Msun_DR"].max(),
        "completeness_min": outer["AST_C_F606W"].min(),
        "alpha_MF_DR": sig["alpha_outer_DR"]
    },
    {
        "region": "all",
        "N": len(valid),
        "mass_min": mass_min,
        "mass_max": mass_max,
        "completeness_min": valid["AST_C_F606W"].min(),
        "alpha_MF_DR": sig["alpha_all_DR"]
    },
])

gate = pd.DataFrame([{
    "layer": "HST_MGCS_lowerMS_mass_function_DRcorrected",
    "physical_mass_function_ready_DR": bool(ready),
    "N_valid_DR": len(valid),
    "mass_min_Msun_DR": mass_min,
    "mass_max_Msun_DR": mass_max,
    "mass_baseline_Msun_DR": mass_baseline,
    "completeness_min_DR": valid["AST_C_F606W"].min() if len(valid) else np.nan,
    "completeness_median_DR": valid["AST_C_F606W"].median() if len(valid) else np.nan,
    "cmd_distance_threshold": MAX_CMD_DISTANCE,
    "phot_err_threshold": MAX_PHOT_ERR,
    "reason": "DR-corrected gate passed" if ready else "DR-corrected gate failed"
}])

summary = pd.DataFrame([{
    "N_valid_DR": len(valid),
    "N_inner_DR": len(inner),
    "N_outer_DR": len(outer),
    "mass_min_Msun_DR": mass_min,
    "mass_max_Msun_DR": mass_max,
    "mass_baseline_Msun_DR": mass_baseline,
    **sig,
    "interpretation_DR": (
        "significant_DR_mass_function_gradient"
        if sig["p_two_sided_permutation_DR"] < 0.05 and sig["delta_alpha_ci975_DR"] < 0
        else "DR_gradient_not_significant_or_needs_robustness"
    )
}])

h.to_csv(OUT_MASS, index=False)
gate.to_csv(OUT_GATE, index=False)
mf.to_csv(OUT_MF, index=False)
summary.to_csv(OUT_SIG, index=False)

print("Saved:")
print(OUT_MASS)
print(OUT_GATE)
print(OUT_MF)
print(OUT_SIG)

print("\nGate:")
print(gate.T.to_string())

print("\nMF slopes:")
print(mf.to_string(index=False))

print("\nSignificance:")
print(summary.T.to_string())