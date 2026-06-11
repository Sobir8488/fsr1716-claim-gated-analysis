# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 19:35:34 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

FILES = {
    "gate": OUT / "10_hst_mgcs_mass_function_gate.csv",
    "mf": OUT / "12_hst_mgcs_mass_function_slopes.csv",
    "sig": OUT / "14_hst_mf_gradient_significance_summary.csv",
    "rob": OUT / "15_hst_mf_gradient_robustness_summary.csv",
    "dr": OUT / "18_hst_DRcorrected_MF_significance.csv",
    "binary": OUT / "19_hst_binary_fraction_summary.csv",
    "contam": OUT / "20_hst_field_contamination_summary.csv",
    "member_mf": OUT / "22_hst_gaiahst_membership_controlled_MF.csv",
    "member_med": OUT / "22_hst_gaiahst_membership_median_mass_test.csv",
    "struct": OUT / "23b_hst_inner_structure_summary_skycoord_FIXED.csv",
    "compare": OUT / "23b_gaia_hst_structure_comparison_skycoord_FIXED.csv",
    "rotation": OUT / "05_gaia_rotation_summary.csv",
    "gaia_struct": OUT / "01_gaia_structural_summary.csv",
}

MASTER_OUT = OUT / "24_FSR1716_final_master_results_table.csv"
CLAIM_OUT = OUT / "24_FSR1716_final_claim_matrix.csv"
TEXT_OUT = OUT / "24_FSR1716_final_manuscript_ready_summary.txt"


def read_csv_safe(path):
    if path.exists():
        return pd.read_csv(path)
    print("Missing:", path)
    return pd.DataFrame()


def val(df, col, row=0, default=np.nan):
    if len(df) == 0 or col not in df.columns:
        return default
    return df.iloc[row][col]


def fmt(x, nd=4):
    try:
        if pd.isna(x):
            return "nan"
        if isinstance(x, str):
            return x
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


data = {k: read_csv_safe(v) for k, v in FILES.items()}

rows = []

# 1. HST physical gate
gate = data["gate"]
rows.append({
    "block": "HST/MGCS lower-MS readiness",
    "parameter": "physical mass-function gate",
    "result": (
        f"ready={val(gate,'physical_mass_function_ready')}; "
        f"N={val(gate,'N_hst_mass')}; "
        f"mass={fmt(val(gate,'mass_min_Msun'),6)}-{fmt(val(gate,'mass_max_Msun'),6)} Msun; "
        f"baseline={fmt(val(gate,'mass_baseline_Msun'),6)} Msun; "
        f"Cmin={fmt(val(gate,'completeness_min'),6)}"
    ),
    "claim_status": "allowed",
    "manuscript_action": "Use as enabled HST/MGCS physical lower-MS test."
})

# 2. Baseline MF slopes
mf = data["mf"]
if len(mf):
    inner = mf[mf["region"].astype(str) == "inner"]
    outer = mf[mf["region"].astype(str) == "outer"]
    allr = mf[mf["region"].astype(str) == "all"]

    ai = float(inner["alpha_MF"].iloc[0]) if len(inner) else np.nan
    ao = float(outer["alpha_MF"].iloc[0]) if len(outer) else np.nan
    aa = float(allr["alpha_MF"].iloc[0]) if len(allr) else np.nan
    da = ao - ai

    rows.append({
        "block": "Baseline MF gradient",
        "parameter": "alpha_inner, alpha_outer, Delta_alpha",
        "result": f"alpha_inner={ai:.4f}; alpha_outer={ao:.4f}; alpha_all={aa:.4f}; Delta_alpha={da:.4f}",
        "claim_status": "candidate_only",
        "manuscript_action": "Report as observed contrast, not detection."
    })

# 3. Significance
sig = data["sig"]
rows.append({
    "block": "MF significance",
    "parameter": "bootstrap/permutation",
    "result": (
        f"Delta_alpha={fmt(val(sig,'delta_alpha_outer_minus_inner'),4)}; "
        f"CI95=[{fmt(val(sig,'delta_alpha_ci025'),4)}, {fmt(val(sig,'delta_alpha_ci975'),4)}]; "
        f"p_two={fmt(val(sig,'p_two_sided_permutation'),4)}"
    ),
    "claim_status": "not_significant",
    "manuscript_action": "Do not claim mass-segregation detection."
})

# 4. Robustness grid
rob = data["rob"]
rows.append({
    "block": "64-configuration robustness",
    "parameter": "CMD/radial/mass-bin grid",
    "result": (
        f"N_config={val(rob,'N_configurations')}; "
        f"N_negative={val(rob,'N_negative_delta')}; "
        f"fraction_negative={fmt(val(rob,'fraction_negative_delta'),4)}; "
        f"N_significant={val(rob,'N_significant_negative')}; "
        f"best_p={fmt(val(rob,'best_p_two_sided'),4)}"
    ),
    "claim_status": "persistent_but_not_significant",
    "manuscript_action": "Use as persistent-sign evidence only."
})

# 5. DR-corrected MF
dr = data["dr"]
rows.append({
    "block": "Differential-reddening-corrected MF",
    "parameter": "DR-corrected Delta_alpha",
    "result": (
        f"N={val(dr,'N_valid_DR')}; "
        f"Delta_alpha_DR={fmt(val(dr,'delta_alpha_outer_minus_inner_DR'),4)}; "
        f"CI95=[{fmt(val(dr,'delta_alpha_ci025_DR'),4)}, {fmt(val(dr,'delta_alpha_ci975_DR'),4)}]; "
        f"p_two_DR={fmt(val(dr,'p_two_sided_permutation_DR'),4)}"
    ),
    "claim_status": "not_significant",
    "manuscript_action": "Use as DR robustness: trend persists but detection gate remains closed."
})

# 6. Binary/CMD broadening
binary = data["binary"]
if len(binary):
    allrow = binary[binary["region"].astype(str) == "all"]
    outer = binary[binary["region"].astype(str) == "outer_R50"]
    inner = binary[binary["region"].astype(str) == "inner_R50"]

    rows.append({
        "block": "Binary/CMD broadening",
        "parameter": "photometric binary-candidate/red-excess diagnostic",
        "result": (
            f"f_binary_band_all={fmt(val(allrow,'f_binary_band'),4)}; "
            f"f_blue_mirror_all={fmt(val(allrow,'f_blue_mirror'),4)}; "
            f"corrected_excess={fmt(val(allrow,'f_binary_excess_corrected'),4)}; "
            f"outer-inner={fmt(val(allrow,'outer_minus_inner_f_binary_band_R50'),4)}"
        ),
        "claim_status": "no_true_binary_excess",
        "manuscript_action": "Use as CMD broadening/systematic diagnostic, not true binary fraction."
    })

# 7. Contamination map
contam = data["contam"]
rows.append({
    "block": "Field contamination-risk",
    "parameter": "empirical relative contamination map",
    "result": (
        f"N_clean={val(contam,'N_clean')}; "
        f"median_p={fmt(val(contam,'median_star_contamination_probability'),4)}; "
        f"mean_p={fmt(val(contam,'mean_star_contamination_probability'),4)}; "
        f"risk_high={val(contam,'risk_high')}; risk_very_high={val(contam,'risk_very_high')}"
    ),
    "claim_status": "allowed_relative_risk_only",
    "manuscript_action": "Call it relative contamination-risk map, not absolute field probability."
})

# 8. Membership-controlled MF
mem = data["member_mf"]
if len(mem):
    base = mem[mem["case"].astype(str) == "all_valid_member_weight"]
    if len(base) == 0:
        base = mem.iloc[[0]]

    rows.append({
        "block": "Gaia/HST membership-controlled MF",
        "parameter": "membership-weighted MF gradient",
        "result": (
            f"N={val(base,'N')}; "
            f"median_Pmem={fmt(val(base,'median_P_mem'),4)}; "
            f"Delta_alpha={fmt(val(base,'delta_alpha_outer_minus_inner'),4)}; "
            f"p_two={fmt(val(base,'p_two_sided_permutation'),4)}"
        ),
        "claim_status": "mass_segregation_not_supported",
        "manuscript_action": "State that MF contrast does not survive membership weighting."
    })

# 9. HST inner structure
struct = data["struct"]
if len(struct):
    best = struct[struct["case"].astype(str) == "HST_member_AST_weighted"]
    if len(best) == 0:
        best = struct.iloc[[0]]

    rows.append({
        "block": "HST inner structure",
        "parameter": "centroid, R50, R90, ellipticity",
        "result": (
            f"RA={fmt(val(best,'ra_centroid_deg_FIXED'),6)} deg; "
            f"Dec={fmt(val(best,'dec_centroid_deg_FIXED'),6)} deg; "
            f"R50={fmt(val(best,'R50_pc'),3)} pc; "
            f"R90={fmt(val(best,'R90_pc'),3)} pc; "
            f"e={fmt(val(best,'ellipticity_sky_FIXED'),3)}"
        ),
        "claim_status": "allowed_inner_structure",
        "manuscript_action": "Use fixed RAEpoch_1/DEEpoch_1 sky coordinates; treat PA as weak because e is small."
    })

# 10. Gaia-HST comparison
cmp = data["compare"]
rows.append({
    "block": "Gaia outer vs HST inner structure",
    "parameter": "scale comparison",
    "result": (
        f"HST/Gaia R50={fmt(val(cmp,'R50_HST_over_Gaia'),3)}; "
        f"HST/Gaia R90={fmt(val(cmp,'R90_HST_over_Gaia'),3)}; "
        f"HST_e={fmt(val(cmp,'HST_ellipticity_sky_FIXED'),3)}; "
        f"Gaia_e={fmt(val(cmp,'Gaia_ellipticity'),3)}"
    ),
    "claim_status": "allowed_selection_limited_comparison",
    "manuscript_action": "Interpret as inner-vs-outer selection/FOV diagnostic, not global morphology contradiction."
})

# 11. Rotation / PM asymmetry
rot = data["rotation"]
rows.append({
    "block": "Gaia PM asymmetry",
    "parameter": "weak rotation/asymmetry diagnostic",
    "result": (
        f"Vrot_peak={fmt(val(rot,'Vrot_peak_masyr'),4)} mas/yr; "
        f"Vrot/sigma={fmt(val(rot,'Vrot_over_sigma'),4)}; "
        f"sign_p={fmt(val(rot,'sign_flip_p'),4)}; "
        f"angle_p={fmt(val(rot,'angle_scramble_p'),4)}; "
        f"flag={val(rot,'rotation_flag')}"
    ),
    "claim_status": "candidate_only",
    "manuscript_action": "Use weak tangential PM asymmetry; do not claim robust internal rotation."
})

master = pd.DataFrame(rows)
master.to_csv(MASTER_OUT, index=False)

claim_rows = [
    {
        "claim": "HST/MGCS physical lower-MS MF test",
        "final_status": "enabled",
        "allowed_wording": "physically enabled lower-MS mass-function test",
        "blocked_wording": "mass-segregation detection",
        "reason": "MF gate passes, but significance, contamination, and membership controls do not support detection."
    },
    {
        "claim": "Mass segregation",
        "final_status": "not_detected",
        "allowed_wording": "persistent but contamination-sensitive candidate MF contrast",
        "blocked_wording": "statistically significant mass segregation",
        "reason": "Baseline/DR trend does not survive membership weighting and is not significant."
    },
    {
        "claim": "HST inner structure",
        "final_status": "allowed",
        "allowed_wording": "HST inner centroid, R50/R90, near-circular inner morphology",
        "blocked_wording": "global cluster morphology from HST alone",
        "reason": "HST ACS/WFC result is field-of-view and selection limited."
    },
    {
        "claim": "Internal rotation",
        "final_status": "candidate_only",
        "allowed_wording": "weak tangential PM asymmetry",
        "blocked_wording": "robust internal rotation detection",
        "reason": "Null tests do not support detection-level rotation claim."
    },
    {
        "claim": "Field contamination",
        "final_status": "relative_risk_only",
        "allowed_wording": "empirical relative contamination-risk map",
        "blocked_wording": "absolute field probability",
        "reason": "No external offset/control field has yet been modelled."
    }
]

claim = pd.DataFrame(claim_rows)
claim.to_csv(CLAIM_OUT, index=False)

text = []
text.append("Final manuscript-ready summary for FSR 1716")
text.append("=" * 55)
text.append("")
text.append(
    "The analysis enables a physical HST/MGCS lower-main-sequence mass-function test "
    "using deep ACS/WFC photometry, an official MIST isochrone, and real MGCS artificial-star "
    "completeness. The baseline and differential-reddening-corrected tests show a negative "
    "outer-minus-inner mass-function slope contrast, but the contrast is not statistically "
    "significant and does not survive empirical Gaia/HST membership or contamination-risk weighting."
)
text.append("")
text.append(
    "The final interpretation is therefore claim-gated: FSR 1716 has a physically enabled, "
    "contamination-sensitive lower-MS mass-function diagnostic, but no secure mass-segregation "
    "detection is claimed."
)
text.append("")
text.append(
    "Independent structural diagnostics strengthen the paper. The corrected HST inner centroid is "
    f"RA={fmt(val(struct[struct['case'].astype(str)=='HST_member_AST_weighted'],'ra_centroid_deg_FIXED'),6)} deg, "
    f"Dec={fmt(val(struct[struct['case'].astype(str)=='HST_member_AST_weighted'],'dec_centroid_deg_FIXED'),6)} deg, "
    f"with R50={fmt(val(struct[struct['case'].astype(str)=='HST_member_AST_weighted'],'R50_pc'),3)} pc and "
    f"R90={fmt(val(struct[struct['case'].astype(str)=='HST_member_AST_weighted'],'R90_pc'),3)} pc. "
    "The HST inner distribution is nearly circular, and the Gaia--HST scale comparison should be "
    "interpreted as an inner-versus-outer selection-function diagnostic."
)
text.append("")
text.append("Recommended final claim wording:")
text.append(
    "We present a claim-gated Gaia--HST/MGCS diagnostic analysis of FSR 1716. "
    "The HST/MGCS lower-main-sequence mass-function layer is physically enabled, but the candidate "
    "radial mass-function contrast remains statistically inconclusive and contamination-sensitive. "
    "We therefore do not claim mass segregation, robust internal rotation, or tidal-tail detection."
)

TEXT_OUT.write_text("\n".join(text), encoding="utf-8")

print("Saved:")
print(MASTER_OUT)
print(CLAIM_OUT)
print(TEXT_OUT)

print("\nMaster table:")
print(master.to_string(index=False))

print("\nClaim matrix:")
print(claim.to_string(index=False))

print("\nText:")
print(TEXT_OUT.read_text(encoding="utf-8"))