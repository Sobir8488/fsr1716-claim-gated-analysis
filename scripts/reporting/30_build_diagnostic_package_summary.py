# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:35:47 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

AST_GRID = ROOT / "FSR_1716_completeness_grid.csv"
HST_MASS = OUT / "11_hst_mgcs_photometry_with_masses.csv"
MF_SLOPES = OUT / "12_hst_mgcs_mass_function_slopes.csv"
MF_BOOT = OUT / "14_hst_mf_gradient_significance_summary.csv"
MF_ROB = OUT / "15_hst_mf_gradient_robustness_summary.csv"
MF_ROB_GRID = OUT / "15_hst_mf_gradient_robustness_grid.csv"
HST_GATE = OUT / "10_hst_mgcs_mass_function_gate.csv"
ROT = OUT / "05_gaia_rotation_summary.csv"
STRUCT = OUT / "01_gaia_structural_summary.csv"
MGCS_PM = ROOT / "mgcs" / "FSR1716_MGCS_HST_astrometry_PM_raw.csv"

SUMMARY_OUT = OUT / "16_FSR1716_novelty_package_summary.csv"
TEXT_OUT = OUT / "16_FSR1716_manuscript_ready_results.txt"
CLAIM_OUT = OUT / "16_FSR1716_final_claim_gate_summary.csv"


def safe_read(path):
    if Path(path).exists():
        return pd.read_csv(path)
    print("Missing:", path)
    return pd.DataFrame()


def first(df, col, default=np.nan):
    if len(df) == 0 or col not in df.columns:
        return default
    return df.iloc[0][col]


def finite_count(s):
    return pd.to_numeric(s, errors="coerce").notna().sum()


rows = []

# ---------------------------------------------------------------------
# 1) AST-corrected completeness map
# ---------------------------------------------------------------------
ast = safe_read(AST_GRID)

if len(ast):
    for filt in sorted(ast["filter"].dropna().astype(str).unique()) if "filter" in ast.columns else ["all"]:
        sub = ast[ast["filter"].astype(str) == filt] if "filter" in ast.columns else ast
        rows.append({
            "package_item": "AST completeness map",
            "parameter": f"C(R,mag) summary {filt}",
            "value": (
                f"N_bins={len(sub)}, "
                f"C_min={pd.to_numeric(sub['C'], errors='coerce').min():.4f}, "
                f"C_median={pd.to_numeric(sub['C'], errors='coerce').median():.4f}, "
                f"C_max={pd.to_numeric(sub['C'], errors='coerce').max():.4f}"
            ),
            "claim_level": "allowed",
            "manuscript_use": "Use as real MGCS artificial-star completeness surface."
        })

# ---------------------------------------------------------------------
# 2) Official MIST-based mass assignment + 3) valid sample definition
# ---------------------------------------------------------------------
gate = safe_read(HST_GATE)

rows.append({
    "package_item": "Official isochrone mass assignment",
    "parameter": "HST lower-MS physical gate",
    "value": (
        f"ready={first(gate, 'physical_mass_function_ready')}; "
        f"N_valid={first(gate, 'N_hst_mass')}; "
        f"mass_range={first(gate, 'mass_min_Msun'):.6g}-{first(gate, 'mass_max_Msun'):.6g} Msun; "
        f"mass_baseline={first(gate, 'mass_baseline_Msun'):.6g} Msun; "
        f"Cmin={first(gate, 'completeness_min'):.6g}; "
        f"Cmedian={first(gate, 'completeness_median'):.6g}"
    ),
    "claim_level": "allowed_for_completeness_corrected_lowerMS_test",
    "manuscript_use": "This is the main physical HST/MGCS lower-MS readiness result."
})

hst = safe_read(HST_MASS)
if len(hst):
    valid_like = hst[
        hst["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
        & (pd.to_numeric(hst["F606W"], errors="coerce") > 0)
        & (pd.to_numeric(hst["F814W"], errors="coerce") > 0)
        & (pd.to_numeric(hst["F606W_err"], errors="coerce") > 0)
        & (pd.to_numeric(hst["F814W_err"], errors="coerce") > 0)
        & (pd.to_numeric(hst["F606W_err"], errors="coerce") < 0.30)
        & (pd.to_numeric(hst["F814W_err"], errors="coerce") < 0.30)
        & pd.to_numeric(hst["iso_mass_Msun"], errors="coerce").notna()
        & (pd.to_numeric(hst["iso_cmd_distance"], errors="coerce") <= 0.75)
        & pd.to_numeric(hst["completeness_C"], errors="coerce").notna()
        & (pd.to_numeric(hst["completeness_C"], errors="coerce") >= 0.50)
    ].copy()

    rows.append({
        "package_item": "Valid lower-MS sample",
        "parameter": "sample definition",
        "value": (
            f"N={len(valid_like)}, "
            f"F606W/F814W positive, err<0.30, CMD_distance<=0.75, C>=0.50, ACSWFC only"
        ),
        "claim_level": "allowed",
        "manuscript_use": "Use as reproducible sample definition for mass-function analysis."
    })

# ---------------------------------------------------------------------
# 4) MF slopes and Delta alpha
# ---------------------------------------------------------------------
mf = safe_read(MF_SLOPES)

if len(mf):
    inner = mf[mf["region"].astype(str) == "inner"]
    outer = mf[mf["region"].astype(str) == "outer"]
    allr = mf[mf["region"].astype(str) == "all"]

    ai = float(inner["alpha_MF"].iloc[0]) if len(inner) else np.nan
    ao = float(outer["alpha_MF"].iloc[0]) if len(outer) else np.nan
    aa = float(allr["alpha_MF"].iloc[0]) if len(allr) else np.nan
    da = ao - ai if np.isfinite(ai) and np.isfinite(ao) else np.nan

    rows.append({
        "package_item": "Completeness-corrected radial MF slopes",
        "parameter": "alpha_inner, alpha_outer, Delta_alpha",
        "value": f"alpha_inner={ai:.6f}; alpha_outer={ao:.6f}; alpha_all={aa:.6f}; Delta_alpha={da:.6f}",
        "claim_level": "candidate_not_detection",
        "manuscript_use": "Report as observed slope contrast; significance controlled by bootstrap/permutation."
    })

# ---------------------------------------------------------------------
# 5) Bootstrap/permutation-gated interpretation
# ---------------------------------------------------------------------
boot = safe_read(MF_BOOT)

if len(boot):
    rows.append({
        "package_item": "MF significance gate",
        "parameter": "bootstrap/permutation result",
        "value": (
            f"Delta_alpha={first(boot, 'delta_alpha_outer_minus_inner'):.6g}; "
            f"CI95=[{first(boot, 'delta_alpha_ci025'):.6g}, {first(boot, 'delta_alpha_ci975'):.6g}]; "
            f"p_two={first(boot, 'p_two_sided_permutation'):.6g}; "
            f"p_one={first(boot, 'p_one_sided_outer_more_negative'):.6g}; "
            f"interpretation={first(boot, 'interpretation')}"
        ),
        "claim_level": "not_significant",
        "manuscript_use": "Do not claim mass-segregation detection."
    })

rob = safe_read(MF_ROB)
robgrid = safe_read(MF_ROB_GRID)

if len(rob):
    rows.append({
        "package_item": "Robustness grid",
        "parameter": "CMD/radial/mass-bin robustness",
        "value": (
            f"N_config={first(rob, 'N_configurations')}; "
            f"N_success={first(rob, 'N_successful_fits')}; "
            f"N_negative={first(rob, 'N_negative_delta')}; "
            f"fraction_negative={first(rob, 'fraction_negative_delta'):.4f}; "
            f"N_marginal={first(rob, 'N_marginal_negative')}; "
            f"N_significant={first(rob, 'N_significant_negative')}; "
            f"best_p={first(rob, 'best_p_two_sided'):.6g}; "
            f"recommendation={first(rob, 'claim_recommendation')}"
        ),
        "claim_level": "persistent_but_not_significant_candidate",
        "manuscript_use": "Use as robustness evidence: persistent sign, no formal detection."
    })

# ---------------------------------------------------------------------
# 6) Gaia+HST/MGCS PM validation + weak tangential asymmetry
# ---------------------------------------------------------------------
pm = safe_read(MGCS_PM)

if len(pm):
    pmra_col = "pmRAc" if "pmRAc" in pm.columns else "pmRA"
    pmde_col = "pmDEc" if "pmDEc" in pm.columns else "pmDE"

    finite_pm = pm[
        pd.to_numeric(pm[pmra_col], errors="coerce").notna()
        & pd.to_numeric(pm[pmde_col], errors="coerce").notna()
    ].copy()

    rows.append({
        "package_item": "Gaia+HST/MGCS PM validation",
        "parameter": "MGCS Gaia-tied PM layer",
        "value": (
            f"N_astrometric_sources={len(pm)}; "
            f"N_finite_PM={len(finite_pm)}; "
            f"median_pmRA={pd.to_numeric(finite_pm[pmra_col], errors='coerce').median():.6g}; "
            f"median_pmDE={pd.to_numeric(finite_pm[pmde_col], errors='coerce').median():.6g}"
        ),
        "claim_level": "allowed_as_external_validation",
        "manuscript_use": "Use as Gaia+HST/MGCS systemic-PM validation layer, not as separate dynamical detection."
    })

rot = safe_read(ROT)

if len(rot):
    rows.append({
        "package_item": "Gaia weak tangential asymmetry",
        "parameter": "rotation/asymmetry diagnostic",
        "value": (
            f"Vrot_peak={first(rot, 'Vrot_peak_masyr'):.6g} mas/yr; "
            f"Vrot_sigma={first(rot, 'Vrot_over_sigma'):.6g}; "
            f"sign_p={first(rot, 'sign_flip_p'):.6g}; "
            f"angle_p={first(rot, 'angle_scramble_p'):.6g}; "
            f"flag={first(rot, 'rotation_flag')}"
        ),
        "claim_level": "candidate_only",
        "manuscript_use": "Call it weak tangential proper-motion asymmetry, not robust rotation detection."
    })

# ---------------------------------------------------------------------
# Write outputs
# ---------------------------------------------------------------------
summary = pd.DataFrame(rows)
summary.to_csv(SUMMARY_OUT, index=False)

claim_rows = [
    {
        "claim": "HST/MGCS lower-MS mass-function test",
        "status": "physically_enabled",
        "allowed_wording": "completeness-corrected HST lower-main-sequence mass-function test",
        "blocked_wording": "definitive mass-segregation detection",
        "reason": "physical gate passed, but bootstrap/permutation significance did not reach detection threshold"
    },
    {
        "claim": "Radial lower-MS MF contrast",
        "status": "persistent_but_not_significant_candidate",
        "allowed_wording": "persistent negative radial MF-slope contrast",
        "blocked_wording": "statistically significant mass-function gradient",
        "reason": "61/64 configurations negative, but no configuration satisfies adopted significant-detection gate"
    },
    {
        "claim": "Gaia weak tangential asymmetry",
        "status": "candidate_only",
        "allowed_wording": "weak tangential proper-motion asymmetry",
        "blocked_wording": "robust internal rotation detection",
        "reason": "null tests and control-field confirmation are not sufficient for robust detection"
    },
]
pd.DataFrame(claim_rows).to_csv(CLAIM_OUT, index=False)

text = []
text.append("FSR 1716 novelty-package manuscript-ready summary")
text.append("=" * 58)
text.append("")
for _, r in summary.iterrows():
    text.append(f"[{r['package_item']}]")
    text.append(f"Parameter: {r['parameter']}")
    text.append(f"Value: {r['value']}")
    text.append(f"Claim level: {r['claim_level']}")
    text.append(f"Manuscript use: {r['manuscript_use']}")
    text.append("")

text.append("Recommended final interpretation")
text.append("-" * 34)
text.append(
    "The HST/MGCS lower-main-sequence mass-function analysis is physically enabled "
    "by MGCS/HST photometry, an official MIST isochrone, and real MGCS artificial-star "
    "completeness. The radial MF-slope contrast is persistent and negative across the "
    "robustness grid, but it does not meet the adopted detection threshold. Therefore, "
    "the result should be presented as a persistent but statistically inconclusive "
    "mass-function-gradient candidate, not as a definitive mass-segregation detection."
)

TEXT_OUT.write_text("\n".join(text), encoding="utf-8")

print("Saved:")
print(SUMMARY_OUT)
print(CLAIM_OUT)
print(TEXT_OUT)
print("\nSummary:")
print(summary.to_string(index=False))