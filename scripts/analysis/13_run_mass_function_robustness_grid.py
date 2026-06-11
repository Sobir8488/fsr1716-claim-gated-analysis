# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 18:08:40 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

HST_FILE = OUT / "11_hst_mgcs_photometry_with_masses.csv"
AST_GRID = ROOT / "FSR_1716_completeness_grid.csv"

ROBUST_GRID_OUT = OUT / "15_hst_mf_gradient_robustness_grid.csv"
ROBUST_SUMMARY_OUT = OUT / "15_hst_mf_gradient_robustness_summary.csv"

# Final uchun 5000 ishlatsa bo‘ladi; test uchun 1000–2000 tezroq.
N_BOOT = 2000
SEED = 1716

CMD_THRESHOLDS = [0.35, 0.50, 0.75, 1.00]
MASS_BIN_NUMBERS = [5, 6, 7, 8]

MAX_PHOT_ERR = 0.30
MIN_COMPLETENESS = 0.50
MIN_COUNT_PER_MASS_BIN = 3

# MGCS FSR-1716 pixel-frame radius
XREF = 5000.0
YREF = 5000.0
SCALE_MAS_PIX = 40.0
SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

rng = np.random.default_rng(SEED)


def num(df, col):
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[col], errors="coerce")


def ensure_fixed_radius_and_ast_completeness(h):
    """
    Pipeline allaqachon patch qilingan bo‘lsa ham, bu funksiya mustaqil tekshiradi:
    R_deg ni MGCS pixel frame orqali qayta hisoblaydi va F606W AST completeness'ni ulaydi.
    """
    h = h.copy()

    h["R_deg_fixed_AST"] = np.sqrt(
        (num(h, "x") - XREF) ** 2 +
        (num(h, "y") - YREF) ** 2
    ) * SCALE_DEG_PIX

    h["R_deg"] = h["R_deg_fixed_AST"]

    ast = pd.read_csv(AST_GRID)

    if "filter" not in ast.columns:
        raise ValueError("AST grid ichida 'filter' ustuni topilmadi.")

    ast606 = ast[ast["filter"].astype(str).str.upper() == "F606W"].copy()

    if len(ast606) == 0:
        raise ValueError("AST grid ichida F606W filter qatorlari topilmadi.")

    # Pipeline completeness_C mavjud bo‘lsa ham, manual mapping qayta qilinadi.
    h["robust_AST_C_F606W"] = np.nan
    h["robust_AST_Cgood_F606W"] = np.nan

    for _, g in ast606.iterrows():
        m = (
            (h["R_deg"] >= g["r_min_deg"]) &
            (h["R_deg"] <  g["r_max_deg"]) &
            (num(h, "F606W") >= g["mag_min"]) &
            (num(h, "F606W") <  g["mag_max"])
        )
        h.loc[m, "robust_AST_C_F606W"] = g["C"]
        if "C_good" in ast606.columns:
            h.loc[m, "robust_AST_Cgood_F606W"] = g["C_good"]

    # Robustlik testlarida C sifatida manual physical AST C ishlatiladi.
    h["C_use"] = h["robust_AST_C_F606W"]

    return h


def base_clean_sample(h):
    mask = (
        h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False) &
        (num(h, "F606W") > 0) &
        (num(h, "F814W") > 0) &
        (num(h, "F606W_err") > 0) &
        (num(h, "F814W_err") > 0) &
        (num(h, "F606W_err") < MAX_PHOT_ERR) &
        (num(h, "F814W_err") < MAX_PHOT_ERR) &
        num(h, "iso_mass_Msun").notna() &
        num(h, "iso_cmd_distance").notna() &
        num(h, "R_deg").notna() &
        num(h, "C_use").notna() &
        (num(h, "C_use") >= MIN_COMPLETENESS)
    )

    out = h[mask].copy()
    out["w"] = 1.0 / np.maximum(num(out, "C_use"), 0.05)
    return out


def fit_alpha(sub, mass_edges):
    if len(sub) < 30:
        return np.nan

    mids = []
    dens = []
    counts = []

    for i in range(len(mass_edges) - 1):
        m0 = mass_edges[i]
        m1 = mass_edges[i + 1]

        q = sub[
            (num(sub, "iso_mass_Msun") >= m0) &
            (num(sub, "iso_mass_Msun") <  m1)
        ]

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

    ok = (
        np.isfinite(mids) &
        np.isfinite(dens) &
        (dens > 0) &
        (counts >= MIN_COUNT_PER_MASS_BIN)
    )

    if ok.sum() < 3:
        return np.nan

    alpha, intercept = np.polyfit(np.log10(mids[ok]), np.log10(dens[ok]), 1)
    return float(alpha)


def make_radial_regions(df, scheme):
    r = num(df, "R_deg")

    if scheme == "R50":
        q50 = np.nanquantile(r, 0.50)
        inner = df[r <= q50].copy()
        middle = pd.DataFrame()
        outer = df[r > q50].copy()
        info = f"inner<=R50={q50:.6g}; outer>R50"

    elif scheme == "R40_R60":
        q40 = np.nanquantile(r, 0.40)
        q60 = np.nanquantile(r, 0.60)
        inner = df[r <= q40].copy()
        middle = df[(r > q40) & (r < q60)].copy()
        outer = df[r >= q60].copy()
        info = f"inner<=R40={q40:.6g}; outer>=R60={q60:.6g}; middle dropped"

    elif scheme == "R33_R67":
        q33 = np.nanquantile(r, 1.0 / 3.0)
        q67 = np.nanquantile(r, 2.0 / 3.0)
        inner = df[r <= q33].copy()
        middle = df[(r > q33) & (r < q67)].copy()
        outer = df[r >= q67].copy()
        info = f"inner<=R33={q33:.6g}; outer>=R67={q67:.6g}; middle dropped"

    elif scheme == "three_radial_bins":
        q33 = np.nanquantile(r, 1.0 / 3.0)
        q67 = np.nanquantile(r, 2.0 / 3.0)
        inner = df[r <= q33].copy()
        middle = df[(r > q33) & (r < q67)].copy()
        outer = df[r >= q67].copy()
        info = f"3 bins: inner<=R33={q33:.6g}; middle; outer>=R67={q67:.6g}"

    else:
        raise ValueError(f"Unknown radial scheme: {scheme}")

    return inner, middle, outer, info


def bootstrap_and_permutation(inner, outer, mass_edges, observed_delta):
    boot_delta = []
    boot_ai = []
    boot_ao = []

    for _ in range(N_BOOT):
        bi = inner.sample(len(inner), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
        bo = outer.sample(len(outer), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))

        ai = fit_alpha(bi, mass_edges)
        ao = fit_alpha(bo, mass_edges)

        if np.isfinite(ai) and np.isfinite(ao):
            boot_ai.append(ai)
            boot_ao.append(ao)
            boot_delta.append(ao - ai)

    boot_delta = np.asarray(boot_delta, dtype=float)
    boot_ai = np.asarray(boot_ai, dtype=float)
    boot_ao = np.asarray(boot_ao, dtype=float)

    # Permutation: radial labelni random almashtiradi, mass/weight distribution saqlanadi.
    data = pd.concat([inner, outer], ignore_index=True)
    labels = np.array([0] * len(inner) + [1] * len(outer))

    perm_delta = []

    for _ in range(N_BOOT):
        lp = rng.permutation(labels)

        pi = data[lp == 0].copy()
        po = data[lp == 1].copy()

        ai = fit_alpha(pi, mass_edges)
        ao = fit_alpha(po, mass_edges)

        if np.isfinite(ai) and np.isfinite(ao):
            perm_delta.append(ao - ai)

    perm_delta = np.asarray(perm_delta, dtype=float)

    if len(perm_delta) > 0 and np.isfinite(observed_delta):
        p_two = (1 + np.sum(np.abs(perm_delta) >= abs(observed_delta))) / (len(perm_delta) + 1)
        p_one = (1 + np.sum(perm_delta <= observed_delta)) / (len(perm_delta) + 1)
    else:
        p_two = np.nan
        p_one = np.nan

    return {
        "boot_N": len(boot_delta),
        "perm_N": len(perm_delta),

        "alpha_inner_boot_median": np.nanmedian(boot_ai) if len(boot_ai) else np.nan,
        "alpha_outer_boot_median": np.nanmedian(boot_ao) if len(boot_ao) else np.nan,

        "delta_alpha_boot_median": np.nanmedian(boot_delta) if len(boot_delta) else np.nan,
        "delta_alpha_ci16": np.nanpercentile(boot_delta, 16) if len(boot_delta) else np.nan,
        "delta_alpha_ci84": np.nanpercentile(boot_delta, 84) if len(boot_delta) else np.nan,
        "delta_alpha_ci025": np.nanpercentile(boot_delta, 2.5) if len(boot_delta) else np.nan,
        "delta_alpha_ci975": np.nanpercentile(boot_delta, 97.5) if len(boot_delta) else np.nan,

        "p_two_sided_permutation": p_two,
        "p_one_sided_outer_more_negative": p_one,
    }


def classify(row):
    delta = row["delta_alpha_outer_minus_inner"]
    p_two = row["p_two_sided_permutation"]
    ci975 = row["delta_alpha_ci975"]

    if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.05 and np.isfinite(ci975) and ci975 < 0:
        return "significant_negative_gradient"
    if np.isfinite(delta) and delta < 0 and np.isfinite(p_two) and p_two < 0.10:
        return "marginal_negative_gradient"
    if np.isfinite(delta) and delta < 0:
        return "negative_but_not_significant"
    if np.isfinite(delta) and delta >= 0:
        return "non_negative_or_opposite_gradient"
    return "failed_fit"


def main():
    h = pd.read_csv(HST_FILE)

    h = ensure_fixed_radius_and_ast_completeness(h)
    clean_all = base_clean_sample(h)

    print("Base clean sample after fixed R + AST mapping:", len(clean_all))
    print("F606W C finite:", clean_all["C_use"].notna().sum())
    print("C min/median:", clean_all["C_use"].min(), clean_all["C_use"].median())

    rows = []

    radial_schemes = ["R50", "R40_R60", "R33_R67", "three_radial_bins"]

    total = len(CMD_THRESHOLDS) * len(MASS_BIN_NUMBERS) * len(radial_schemes)
    counter = 0

    for cmd_thr in CMD_THRESHOLDS:
        sample_cmd = clean_all[num(clean_all, "iso_cmd_distance") <= cmd_thr].copy()

        for n_bins in MASS_BIN_NUMBERS:
            if len(sample_cmd) < 50:
                continue

            mass_min = float(num(sample_cmd, "iso_mass_Msun").min())
            mass_max = float(num(sample_cmd, "iso_mass_Msun").max())
            mass_edges = np.linspace(mass_min, mass_max, n_bins + 1)

            for scheme in radial_schemes:
                counter += 1
                print(f"\n[{counter}/{total}] CMD<={cmd_thr}, bins={n_bins}, scheme={scheme}")

                inner, middle, outer, radial_info = make_radial_regions(sample_cmd, scheme)

                alpha_inner = fit_alpha(inner, mass_edges)
                alpha_outer = fit_alpha(outer, mass_edges)
                alpha_middle = fit_alpha(middle, mass_edges) if len(middle) else np.nan
                alpha_all = fit_alpha(sample_cmd, mass_edges)

                delta = alpha_outer - alpha_inner if np.isfinite(alpha_inner) and np.isfinite(alpha_outer) else np.nan

                stats = bootstrap_and_permutation(inner, outer, mass_edges, delta)

                row = {
                    "cmd_distance_threshold": cmd_thr,
                    "n_mass_bins": n_bins,
                    "radial_scheme": scheme,
                    "radial_info": radial_info,

                    "N_total": len(sample_cmd),
                    "N_inner": len(inner),
                    "N_middle": len(middle),
                    "N_outer": len(outer),

                    "mass_min_Msun": mass_min,
                    "mass_max_Msun": mass_max,
                    "mass_baseline_Msun": mass_max - mass_min,

                    "Cmin": float(num(sample_cmd, "C_use").min()),
                    "Cmedian": float(num(sample_cmd, "C_use").median()),

                    "alpha_inner": alpha_inner,
                    "alpha_middle": alpha_middle,
                    "alpha_outer": alpha_outer,
                    "alpha_all": alpha_all,
                    "delta_alpha_outer_minus_inner": delta,
                }

                row.update(stats)
                row["interpretation"] = classify(row)

                rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv(ROBUST_GRID_OUT, index=False)

    print("\nSaved robustness grid:")
    print(ROBUST_GRID_OUT)

    # Summary
    n_total = len(res)
    n_fit = res["delta_alpha_outer_minus_inner"].notna().sum()
    n_negative = (res["delta_alpha_outer_minus_inner"] < 0).sum()
    n_significant = (res["interpretation"] == "significant_negative_gradient").sum()
    n_marginal = (res["interpretation"] == "marginal_negative_gradient").sum()

    best = res.sort_values("p_two_sided_permutation", na_position="last").head(10)

    summary = pd.DataFrame([{
        "N_configurations": n_total,
        "N_successful_fits": int(n_fit),
        "N_negative_delta": int(n_negative),
        "fraction_negative_delta": n_negative / n_fit if n_fit else np.nan,
        "N_significant_negative": int(n_significant),
        "N_marginal_negative": int(n_marginal),
        "best_p_two_sided": float(res["p_two_sided_permutation"].min()),
        "median_delta_alpha": float(res["delta_alpha_outer_minus_inner"].median()),
        "claim_recommendation": (
            "robust_significant_detection"
            if n_significant >= max(3, 0.25 * n_fit)
            else "persistent_but_not_significant_candidate"
            if n_negative / n_fit >= 0.70
            else "configuration_dependent_or_not_significant"
        )
    }])

    summary.to_csv(ROBUST_SUMMARY_OUT, index=False)

    print("\nSaved robustness summary:")
    print(ROBUST_SUMMARY_OUT)
    print(summary.T.to_string())

    print("\nTop 10 smallest p-values:")
    show_cols = [
        "cmd_distance_threshold", "n_mass_bins", "radial_scheme",
        "N_total", "N_inner", "N_outer",
        "alpha_inner", "alpha_outer", "delta_alpha_outer_minus_inner",
        "delta_alpha_ci025", "delta_alpha_ci975",
        "p_two_sided_permutation", "p_one_sided_outer_more_negative",
        "interpretation"
    ]
    print(best[show_cols].to_string(index=False))

    print("\nInterpretation counts:")
    print(res["interpretation"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()