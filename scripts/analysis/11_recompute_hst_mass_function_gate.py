# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 17:37:15 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST_MASS_FILE = OUT / "11_hst_mgcs_photometry_with_masses.csv"
GATE_FILE = OUT / "10_hst_mgcs_mass_function_gate.csv"
CLAIM_FILE = OUT / "13_claim_registry_for_manuscript.csv"

VALID_OUT = OUT / "11b_hst_lowerMS_valid_mass_function_sample.csv"
GATE_OUT = OUT / "10b_hst_mgcs_mass_function_gate_recomputed.csv"
CLAIM_OUT = OUT / "13b_claim_registry_for_manuscript_recomputed.csv"

# Conservative thresholds
MAX_PHOT_ERR = 0.30
MAX_CMD_DISTANCE = 0.35
MIN_COMPLETENESS = 0.50
MIN_N_VALID = 500
MIN_MASS_BASELINE = 0.20

h = pd.read_csv(HST_MASS_FILE)

def num(col):
    if col not in h.columns:
        return pd.Series(np.nan, index=h.index)
    return pd.to_numeric(h[col], errors="coerce")

F606W = num("F606W")
F814W = num("F814W")
e606 = num("F606W_err")
e814 = num("F814W_err")
mass = num("iso_mass_Msun")
cmd_dist = num("iso_cmd_distance")
C = num("completeness_C")

if "Inst" in h.columns:
    inst = h["Inst"].astype(str).str.upper()
else:
    inst = pd.Series("", index=h.index)

masks = []
masks.append(("all rows", pd.Series(True, index=h.index)))
masks.append(("ACSWFC only", inst.str.contains("ACSWFC", na=False)))
masks.append(("positive F606W and F814W", (F606W > 0) & (F814W > 0)))
masks.append(("positive photometric errors", (e606 > 0) & (e814 > 0)))
masks.append((f"errors < {MAX_PHOT_ERR}", (e606 < MAX_PHOT_ERR) & (e814 < MAX_PHOT_ERR)))
masks.append(("finite isochrone mass", mass.notna()))
masks.append((f"iso CMD distance <= {MAX_CMD_DISTANCE}", cmd_dist.notna() & (cmd_dist <= MAX_CMD_DISTANCE)))
masks.append((f"completeness_C >= {MIN_COMPLETENESS}", C.notna() & (C >= MIN_COMPLETENESS)))

current = pd.Series(True, index=h.index)

print("\nStepwise valid-sample counts:")
for name, m in masks:
    current = current & m
    print(f"{name:35s}: {int(current.sum())}")

valid = h[current].copy()

valid.to_csv(VALID_OUT, index=False)

print("\nSaved valid sample:")
print(VALID_OUT)
print("N_valid =", len(valid))

if len(valid) > 0:
    valid_mass = pd.to_numeric(valid["iso_mass_Msun"], errors="coerce")
    valid_C = pd.to_numeric(valid["completeness_C"], errors="coerce")

    mass_min = float(valid_mass.min())
    mass_max = float(valid_mass.max())
    mass_baseline = mass_max - mass_min
    Cmin = float(valid_C.min())
    Cmedian = float(valid_C.median())

    print("\nValid mass-function diagnostics:")
    print("N_valid =", len(valid))
    print("mass_min =", mass_min)
    print("mass_max =", mass_max)
    print("mass_baseline =", mass_baseline)
    print("Cmin =", Cmin)
    print("Cmedian =", Cmedian)

    ready = (
        len(valid) >= MIN_N_VALID
        and np.isfinite(mass_baseline)
        and mass_baseline >= MIN_MASS_BASELINE
        and np.isfinite(Cmin)
        and Cmin >= MIN_COMPLETENESS
    )
else:
    mass_min = np.nan
    mass_max = np.nan
    mass_baseline = np.nan
    Cmin = np.nan
    Cmedian = np.nan
    ready = False

# Recompute gate table without overwriting original
gate = pd.read_csv(GATE_FILE)

gate.loc[0, "N_hst_mass"] = len(valid)
gate.loc[0, "mass_min_Msun"] = mass_min
gate.loc[0, "mass_max_Msun"] = mass_max
gate.loc[0, "mass_baseline_Msun"] = mass_baseline
gate.loc[0, "completeness_min"] = Cmin
gate.loc[0, "completeness_median"] = Cmedian
gate.loc[0, "ast_physical"] = True
gate.loc[0, "official_isochrone"] = True

if ready:
    gate.loc[0, "physical_mass_function_ready"] = True
    gate.loc[0, "reason"] = (
        "passed recomputed post-mass gate: HST photometry, official isochrone, "
        "and physical MGCS AST completeness are present"
    )
else:
    gate.loc[0, "physical_mass_function_ready"] = False
    gate.loc[0, "reason"] = (
        "failed recomputed post-mass gate after valid-sample filtering: "
        f"N={len(valid)}, mass_baseline={mass_baseline}, Cmin={Cmin}"
    )

gate.to_csv(GATE_OUT, index=False)

print("\nSaved recomputed gate:")
print(GATE_OUT)
print(gate.T.to_string())

# Update claim registry without overwriting original
claim = pd.read_csv(CLAIM_FILE)

row = claim["claim"].astype(str).str.contains(
    "Physical mass segregation / radial mass-function gradient from HST lower MS",
    regex=False
)

if row.any():
    if ready:
        claim.loc[row, "status"] = "allowed_for_completeness_corrected_lowerMS_mass_function_test"
        claim.loc[row, "evidence"] = (
            f"HST=present; AST=physical; official_iso=True; "
            f"N_valid={len(valid)}; Δm={mass_baseline:.3f} Msun; Cmin={Cmin:.3f}"
        )
        claim.loc[row, "manuscript_action"] = (
            "Present as a completeness-corrected HST lower-main-sequence mass-function test. "
            "Do not call it a mass-segregation detection unless radial-slope significance tests pass."
        )
    else:
        claim.loc[row, "status"] = "blocked_after_valid_sample_filtering"
        claim.loc[row, "evidence"] = (
            f"HST=present; AST=physical; official_iso=True; "
            f"N_valid={len(valid)}; Δm={mass_baseline}; Cmin={Cmin}"
        )
        claim.loc[row, "manuscript_action"] = (
            "Report that all external layers are ingested, but the filtered lower-MS mass-function "
            "sample does not yet pass the numerical gate."
        )

claim.to_csv(CLAIM_OUT, index=False)

print("\nSaved recomputed claim registry:")
print(CLAIM_OUT)
print(claim.to_string(index=False))