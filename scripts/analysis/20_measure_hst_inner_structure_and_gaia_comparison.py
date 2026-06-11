# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 19:25:47 2026

@author: USER
"""
# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "outputs_FSR1716_claim_gated_mgcs_hst_iso_ast"

# Prefer membership table if available
HST_CANDIDATES = [
    OUT / "22_hst_gaiahst_empirical_membership_table.csv",
    OUT / "18_hst_DRcorrected_photometry_with_masses.csv",
    OUT / "11_hst_mgcs_photometry_with_masses.csv",
]

GAIA_STRUCT = OUT / "01_gaia_structural_summary.csv"
PARAMS = ROOT / "FSR_1716_literature_params.csv"

SUMMARY_OUT = OUT / "23_hst_inner_structure_summary.csv"
PROFILE_OUT = OUT / "23_hst_inner_structure_radial_profile.csv"
COMPARE_OUT = OUT / "23_gaia_hst_structure_comparison.csv"
TEXT_OUT = OUT / "23_hst_inner_structure_manuscript_ready.txt"

# MGCS FSR-1716 pixel-frame metadata
XREF = 5000.0
YREF = 5000.0
SCALE_MAS_PIX = 40.0
SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

MAX_PHOT_ERR = 0.30
MIN_COMPLETENESS = 0.50


def find_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("No HST table found among candidates.")


def num(df, c):
    if c not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[c], errors="coerce")


def weighted_percentile(values, weights, q):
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
    return float(v[np.searchsorted(cw, q / 100.0 * cw[-1])])


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if m.sum() == 0:
        return np.nan
    return float(np.sum(values[m] * weights[m]) / np.sum(weights[m]))


def weighted_cov_2d(x, y, w):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x = x[m]
    y = y[m]
    w = w[m]

    if len(x) < 10:
        return None

    w = w / np.sum(w)
    x0 = np.sum(w * x)
    y0 = np.sum(w * y)

    dx = x - x0
    dy = y - y0

    cxx = np.sum(w * dx * dx)
    cyy = np.sum(w * dy * dy)
    cxy = np.sum(w * dx * dy)

    return np.array([[cxx, cxy], [cxy, cyy]]), x0, y0


def shape_from_cov(cov):
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    if vals[0] <= 0 or vals[1] < 0:
        return np.nan, np.nan, np.nan, np.nan

    a = np.sqrt(vals[0])
    b = np.sqrt(vals[1])
    ellipticity = 1.0 - b / a if a > 0 else np.nan

    # Pixel-frame PA: from +x axis toward +y axis, modulo 180
    vx, vy = vecs[:, 0]
    pa_pix = (np.degrees(np.arctan2(vy, vx)) + 180.0) % 180.0

    return a, b, ellipticity, pa_pix


def shape_sky(ra_deg, dec_deg, w):
    ra_deg = np.asarray(ra_deg, dtype=float)
    dec_deg = np.asarray(dec_deg, dtype=float)
    w = np.asarray(w, dtype=float)

    m = np.isfinite(ra_deg) & np.isfinite(dec_deg) & np.isfinite(w) & (w > 0)
    if m.sum() < 20:
        return dict(
            ra_centroid_deg=np.nan,
            dec_centroid_deg=np.nan,
            ellipticity_sky=np.nan,
            PA_sky_deg_E_of_N=np.nan,
            a_sky_arcsec=np.nan,
            b_sky_arcsec=np.nan,
        )

    ra = ra_deg[m]
    dec = dec_deg[m]
    ww = w[m]

    ra0 = weighted_mean(ra, ww)
    dec0 = weighted_mean(dec, ww)

    east = (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    north = (dec - dec0) * 3600.0

    cov_pack = weighted_cov_2d(east, north, ww)
    if cov_pack is None:
        return dict(
            ra_centroid_deg=ra0,
            dec_centroid_deg=dec0,
            ellipticity_sky=np.nan,
            PA_sky_deg_E_of_N=np.nan,
            a_sky_arcsec=np.nan,
            b_sky_arcsec=np.nan,
        )

    cov, _, _ = cov_pack
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    a = np.sqrt(vals[0])
    b = np.sqrt(vals[1])
    e = 1.0 - b / a if a > 0 else np.nan

    # sky PA measured east of north: atan2(east component, north component)
    v_east, v_north = vecs[:, 0]
    pa = (np.degrees(np.arctan2(v_east, v_north)) + 180.0) % 180.0

    return dict(
        ra_centroid_deg=ra0,
        dec_centroid_deg=dec0,
        ellipticity_sky=e,
        PA_sky_deg_E_of_N=pa,
        a_sky_arcsec=a,
        b_sky_arcsec=b,
    )


def iterative_inner_centroid(df, weight_col):
    x = num(df, "x")
    y = num(df, "y")
    w = num(df, weight_col)

    x0 = weighted_percentile(x, w, 50)
    y0 = weighted_percentile(y, w, 50)

    if not np.isfinite(x0) or not np.isfinite(y0):
        return np.nan, np.nan

    work = df.copy()

    for _ in range(5):
        r = np.sqrt((num(work, "x") - x0) ** 2 + (num(work, "y") - y0) ** 2)
        rlim = weighted_percentile(r, num(work, weight_col), 60)

        sub = work[r <= rlim].copy()
        if len(sub) < 30:
            break

        x0_new = weighted_mean(num(sub, "x"), num(sub, weight_col))
        y0_new = weighted_mean(num(sub, "y"), num(sub, weight_col))

        if not np.isfinite(x0_new) or not np.isfinite(y0_new):
            break

        if abs(x0_new - x0) < 0.01 and abs(y0_new - y0) < 0.01:
            x0, y0 = x0_new, y0_new
            break

        x0, y0 = x0_new, y0_new

    return float(x0), float(y0)


def compute_case(df, case_name, weight_col, distance_kpc):
    if len(df) < 50:
        return None, None

    x0, y0 = iterative_inner_centroid(df, weight_col)

    dpx = num(df, "x") - x0
    dpy = num(df, "y") - y0

    R_pix = np.sqrt(dpx**2 + dpy**2)
    R_deg = R_pix * SCALE_DEG_PIX
    R_arcsec = R_deg * 3600.0
    R_pc = np.deg2rad(R_deg) * distance_kpc * 1000.0

    work = df.copy()
    work["R_pix_from_HST_centroid"] = R_pix
    work["R_deg_from_HST_centroid"] = R_deg
    work["R_arcsec_from_HST_centroid"] = R_arcsec
    work["R_pc_from_HST_centroid"] = R_pc

    w = num(work, weight_col)

    R10_deg = weighted_percentile(R_deg, w, 10)
    R50_deg = weighted_percentile(R_deg, w, 50)
    R90_deg = weighted_percentile(R_deg, w, 90)

    R10_pc = np.deg2rad(R10_deg) * distance_kpc * 1000.0
    R50_pc = np.deg2rad(R50_deg) * distance_kpc * 1000.0
    R90_pc = np.deg2rad(R90_deg) * distance_kpc * 1000.0

    # Shape inside R90 to reduce edge leverage
    inner_shape = work[work["R_deg_from_HST_centroid"] <= R90_deg].copy()

    cov_pack = weighted_cov_2d(
        num(inner_shape, "x") - x0,
        num(inner_shape, "y") - y0,
        num(inner_shape, weight_col),
    )

    if cov_pack is not None:
        cov, _, _ = cov_pack
        a_pix, b_pix, e_pix, pa_pix = shape_from_cov(cov)
    else:
        a_pix = b_pix = e_pix = pa_pix = np.nan

    sky = shape_sky(
        num(inner_shape, "ra") if "ra" in inner_shape.columns else num(inner_shape, "_RA.icrs"),
        num(inner_shape, "dec") if "dec" in inner_shape.columns else num(inner_shape, "_DE.icrs"),
        num(inner_shape, weight_col),
    )

    out = {
        "case": case_name,
        "N": len(work),
        "weight_col": weight_col,
        "x_centroid_pix": x0,
        "y_centroid_pix": y0,
        "dx_from_MGCS_ref_pix": x0 - XREF,
        "dy_from_MGCS_ref_pix": y0 - YREF,
        "offset_from_MGCS_ref_arcsec": np.sqrt((x0 - XREF)**2 + (y0 - YREF)**2) * SCALE_MAS_PIX / 1000.0,
        "R10_deg": R10_deg,
        "R50_deg": R50_deg,
        "R90_deg": R90_deg,
        "R10_arcsec": R10_deg * 3600.0,
        "R50_arcsec": R50_deg * 3600.0,
        "R90_arcsec": R90_deg * 3600.0,
        "R10_pc": R10_pc,
        "R50_pc": R50_pc,
        "R90_pc": R90_pc,
        "ellipticity_pixel": e_pix,
        "PA_pixel_deg_from_x": pa_pix,
        "a_pixel_rms": a_pix,
        "b_pixel_rms": b_pix,
        **sky,
        "distance_kpc": distance_kpc,
        "radius_mode": "MGCS_pixel_frame_iterative_inner_centroid",
        "shape_region": "R<=R90_HST",
    }

    # Radial profile: equal-number annuli
    edges = np.nanquantile(R_deg[np.isfinite(R_deg)], np.linspace(0, 1, 9))
    edges = np.unique(edges)

    prof_rows = []
    for i in range(len(edges) - 1):
        q = work[
            (work["R_deg_from_HST_centroid"] >= edges[i])
            & (work["R_deg_from_HST_centroid"] < edges[i + 1])
        ].copy()

        if len(q) == 0:
            continue

        area_deg2 = np.pi * (edges[i + 1] ** 2 - edges[i] ** 2)
        wsum = num(q, weight_col).sum()

        prof_rows.append({
            "case": case_name,
            "annulus": i + 1,
            "r_min_deg": edges[i],
            "r_max_deg": edges[i + 1],
            "r_mid_deg": 0.5 * (edges[i] + edges[i + 1]),
            "r_mid_arcsec": 0.5 * (edges[i] + edges[i + 1]) * 3600.0,
            "N": len(q),
            "weight_sum": wsum,
            "area_deg2_circular_approx": area_deg2,
            "number_density_deg2": len(q) / area_deg2 if area_deg2 > 0 else np.nan,
            "weighted_density_deg2": wsum / area_deg2 if area_deg2 > 0 else np.nan,
            "median_F606W": np.nanmedian(num(q, "F606W")),
            "median_mass": np.nanmedian(num(q, "mass_use")) if "mass_use" in q.columns else np.nan,
            "median_P_mem": np.nanmedian(num(q, "P_mem_empirical")) if "P_mem_empirical" in q.columns else np.nan,
            "median_p_contam": np.nanmedian(num(q, "p_contam_empirical_star")) if "p_contam_empirical_star" in q.columns else np.nan,
        })

    return out, pd.DataFrame(prof_rows)


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
hst_path = find_existing(HST_CANDIDATES)
h = pd.read_csv(hst_path)

if PARAMS.exists():
    params = pd.read_csv(PARAMS)
    if "distance_kpc" in params.columns:
        distance_kpc = float(params.iloc[0]["distance_kpc"])
    else:
        distance_kpc = 7.5
else:
    distance_kpc = 7.5

# mass column for profiles
if "iso_mass_Msun_DR" in h.columns:
    h["mass_use"] = num(h, "iso_mass_Msun_DR")
elif "iso_mass_Msun" in h.columns:
    h["mass_use"] = num(h, "iso_mass_Msun")
else:
    h["mass_use"] = np.nan

# completeness
if "AST_C_F606W" in h.columns:
    h["C_use"] = num(h, "AST_C_F606W")
elif "completeness_C" in h.columns:
    h["C_use"] = num(h, "completeness_C")
else:
    h["C_use"] = np.nan

h["weight_unweighted"] = 1.0
h["weight_AST"] = np.where(h["C_use"].notna() & (h["C_use"] > 0), 1.0 / np.maximum(h["C_use"], 0.05), np.nan)

if "P_mem_empirical" in h.columns:
    h["weight_member_AST"] = h["weight_AST"] * num(h, "P_mem_empirical")
else:
    h["weight_member_AST"] = np.nan

if "p_contam_empirical_star" in h.columns:
    h["weight_low_contam"] = h["weight_AST"] * np.maximum(1.0 - num(h, "p_contam_empirical_star"), 0.0)
else:
    h["weight_low_contam"] = np.nan

# Clean HST structural sample
mag606 = num(h, "F606W_DRcorr") if "F606W_DRcorr" in h.columns else num(h, "F606W")
mag814 = num(h, "F814W_DRcorr") if "F814W_DRcorr" in h.columns else num(h, "F814W")

clean = h[
    h["Inst"].astype(str).str.upper().str.contains("ACSWFC", na=False)
    & num(h, "x").notna()
    & num(h, "y").notna()
    & (mag606 > 0)
    & (mag814 > 0)
    & (num(h, "F606W_err") > 0)
    & (num(h, "F814W_err") > 0)
    & (num(h, "F606W_err") < MAX_PHOT_ERR)
    & (num(h, "F814W_err") < MAX_PHOT_ERR)
    & h["C_use"].notna()
    & (h["C_use"] >= MIN_COMPLETENESS)
].copy()

print("HST source table:", hst_path)
print("Clean ACSWFC structural sample:", len(clean))
print("Distance kpc:", distance_kpc)

cases = [
    ("HST_clean_unweighted", "weight_unweighted"),
    ("HST_AST_weighted", "weight_AST"),
]

if clean["weight_member_AST"].notna().sum() >= 100:
    cases.append(("HST_member_AST_weighted", "weight_member_AST"))

if clean["weight_low_contam"].notna().sum() >= 100:
    cases.append(("HST_low_contam_weighted", "weight_low_contam"))

summary_rows = []
profiles = []

for case_name, weight_col in cases:
    sub = clean[clean[weight_col].notna() & (clean[weight_col] > 0)].copy()
    print("\nCase:", case_name, "N=", len(sub))

    out, prof = compute_case(sub, case_name, weight_col, distance_kpc)

    if out is not None:
        summary_rows.append(out)
    if prof is not None and len(prof):
        profiles.append(prof)

summary = pd.DataFrame(summary_rows)
profile = pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame()

summary.to_csv(SUMMARY_OUT, index=False)
profile.to_csv(PROFILE_OUT, index=False)

# ---------------------------------------------------------------------
# Gaia outer vs HST inner comparison
# ---------------------------------------------------------------------
gaia = pd.read_csv(GAIA_STRUCT) if GAIA_STRUCT.exists() else pd.DataFrame()

best_case = "HST_member_AST_weighted" if "HST_member_AST_weighted" in summary["case"].values else "HST_AST_weighted"
hst_best = summary[summary["case"] == best_case].iloc[0].to_dict() if len(summary) else {}

def find_col(df, keys):
    if len(df) == 0:
        return None
    cols = list(df.columns)
    for c in cols:
        cl = c.lower()
        if all(k.lower() in cl for k in keys):
            return c
    return None

g_R50 = find_col(gaia, ["R50"])
g_R90 = find_col(gaia, ["R90"])
g_e = find_col(gaia, ["ellipt"])
g_pa = find_col(gaia, ["PA"])

comparison = pd.DataFrame([{
    "HST_best_case": best_case,
    "HST_N": hst_best.get("N", np.nan),
    "HST_R50_deg": hst_best.get("R50_deg", np.nan),
    "HST_R50_pc": hst_best.get("R50_pc", np.nan),
    "HST_R90_deg": hst_best.get("R90_deg", np.nan),
    "HST_R90_pc": hst_best.get("R90_pc", np.nan),
    "HST_ellipticity_sky": hst_best.get("ellipticity_sky", np.nan),
    "HST_PA_sky_deg_E_of_N": hst_best.get("PA_sky_deg_E_of_N", np.nan),
    "HST_centroid_RA_deg": hst_best.get("ra_centroid_deg", np.nan),
    "HST_centroid_Dec_deg": hst_best.get("dec_centroid_deg", np.nan),
    "HST_offset_from_MGCS_ref_arcsec": hst_best.get("offset_from_MGCS_ref_arcsec", np.nan),

    "Gaia_R50_deg": float(gaia.iloc[0][g_R50]) if g_R50 else np.nan,
    "Gaia_R90_deg": float(gaia.iloc[0][g_R90]) if g_R90 else np.nan,
    "Gaia_ellipticity": float(gaia.iloc[0][g_e]) if g_e else np.nan,
    "Gaia_PA_deg": float(gaia.iloc[0][g_pa]) if g_pa else np.nan,

    "R50_HST_over_Gaia": (
        hst_best.get("R50_deg", np.nan) / float(gaia.iloc[0][g_R50])
        if g_R50 and np.isfinite(hst_best.get("R50_deg", np.nan)) else np.nan
    ),
    "R90_HST_over_Gaia": (
        hst_best.get("R90_deg", np.nan) / float(gaia.iloc[0][g_R90])
        if g_R90 and np.isfinite(hst_best.get("R90_deg", np.nan)) else np.nan
    ),
    "comparison_note": "HST inner ACSWFC structure versus Gaia outer/member-selected structure; HST values are field-of-view limited."
}])

comparison.to_csv(COMPARE_OUT, index=False)

# ---------------------------------------------------------------------
# Manuscript-ready text
# ---------------------------------------------------------------------
text = []
text.append("HST inner structural parameters for FSR 1716")
text.append("=" * 54)
text.append("")
text.append(f"HST table used: {hst_path.name}")
text.append(f"Clean ACS/WFC structural sample: N={len(clean)}")
text.append(f"Best structural case: {best_case}")
text.append("")

if len(summary):
    b = hst_best
    text.append(
        f"The HST inner centroid is x={b.get('x_centroid_pix', np.nan):.2f}, "
        f"y={b.get('y_centroid_pix', np.nan):.2f} pixels, corresponding to an offset of "
        f"{b.get('offset_from_MGCS_ref_arcsec', np.nan):.2f} arcsec from the nominal MGCS reference pixel."
    )
    text.append(
        f"The HST half-number radius is R50={b.get('R50_deg', np.nan):.6f} deg "
        f"({b.get('R50_arcsec', np.nan):.2f} arcsec; {b.get('R50_pc', np.nan):.3f} pc for D={distance_kpc:.2f} kpc), "
        f"and R90={b.get('R90_deg', np.nan):.6f} deg "
        f"({b.get('R90_arcsec', np.nan):.2f} arcsec; {b.get('R90_pc', np.nan):.3f} pc)."
    )
    text.append(
        f"The sky-plane inner ellipticity estimate is e={b.get('ellipticity_sky', np.nan):.3f}, "
        f"with PA={b.get('PA_sky_deg_E_of_N', np.nan):.2f} deg east of north. "
        "These shape parameters are HST-field limited and should be used as inner-structure diagnostics, not as global cluster morphology."
    )
    text.append("")

if len(comparison):
    c = comparison.iloc[0]
    text.append("Gaia--HST comparison:")
    text.append(
        f"HST/Gaia R50 ratio = {c['R50_HST_over_Gaia']:.3f}; "
        f"HST/Gaia R90 ratio = {c['R90_HST_over_Gaia']:.3f}. "
        "A direct interpretation must account for the different selection functions and the HST field-of-view limit."
    )

TEXT_OUT.write_text("\n".join(text), encoding="utf-8")

print("\nSaved:")
print(SUMMARY_OUT)
print(PROFILE_OUT)
print(COMPARE_OUT)
print(TEXT_OUT)

print("\nSummary:")
print(summary.to_string(index=False))

print("\nComparison:")
print(comparison.T.to_string())

print("\nManuscript text:")
print(TEXT_OUT.read_text(encoding="utf-8"))
