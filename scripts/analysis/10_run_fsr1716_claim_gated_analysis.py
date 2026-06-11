#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_fsr1716_claim_gated_analysis.py

A conservative, claim-gated Python pipeline for strengthening a Gaia-only
FSR 1716 manuscript into a Gaia+HST/MGCS-ready analysis.

Core design:
  1) Reproduce the supplied Gaia DR3 structural/kinematic/photometric diagnostics.
  2) Add adapters for official PARSEC/MIST/BaSTI isochrones.
  3) Add adapters for HST/MGCS deep lower-main-sequence photometry.
  4) Add artificial-star-test completeness and completeness-corrected mass-function slopes.
  5) Add Gaia/HST absolute proper-motion and MAST/Gaia metadata harvesters when astroquery exists.
  6) Gate every physical claim so the manuscript cannot overclaim unsupported discovery results.

Typical local run:
    python run_fsr1716_claim_gated_analysis.py --root . --out outputs_FSR1716_claim_gated_mgcs --make-plots

Remote metadata run, if astroquery+astropy are installed and internet is available:
    python run_fsr1716_claim_gated_analysis.py --root . --out outputs --download-mast --download-gaia-quality

Important:
  - The supplied seed isochrone is deliberately treated as NOT official unless metadata/columns prove otherwise.
  - The supplied Gaia-derived completeness grid is deliberately treated as diagnostic only when physical_flag=0.
  - HST/MGCS photometry and artificial-star tests are auto-detected from common filenames, or passed explicitly.

Author: generated for FSR-1716 manuscript development
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Any

import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
    from scipy.optimize import curve_fit
except Exception:  # pragma: no cover
    cKDTree = None
    curve_fit = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

KMS_PER_MASYR_KPC = 4.74047
DEG_TO_RAD = math.pi / 180.0
RNG_DEFAULT = 1716

# MGCS FSR-1716 reference frame from ARTIFICIAL/FSR-1716.ASTRO.IO.
MGCS_XREF_PIX = 5000.0
MGCS_YREF_PIX = 5000.0
MGCS_SCALE_MAS_PIX = 40.0
MGCS_SCALE_DEG_PIX = MGCS_SCALE_MAS_PIX / 1000.0 / 3600.0


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    root: Path
    out: Path

    gaia_catalogue: Path = Path("FSR_1716_gaia_catalogue.csv")
    literature_params: Path = Path("FSR_1716_literature_params.csv")
    external_params: Path = Path("FSR_1716_external_cluster_params.csv")
    seed_isochrone: Path = Path("FSR_1716_isochrone.csv")
    completeness_grid: Path = Path("FSR_1716_completeness_grid.csv")
    reference_profile: Path = Path("FSR_1716_reference_profile.csv")
    gaia_adql_template: Path = Path("FSR_1716_GaiaDR3_optional_ADQL.sql")

    official_isochrone: Optional[Path] = None
    hst_photometry: Optional[Path] = None
    hst_artificial_stars: Optional[Path] = None
    hst_gaia_pm: Optional[Path] = None
    control_fields: Optional[Path] = None

    pmin_primary: float = 0.90
    qmin_primary: int = 2
    pm_clip_sigma: float = 5.0
    n_radial_bins: int = 8
    n_bootstrap: int = 2000
    seed: int = RNG_DEFAULT

    mass_baseline_min_msun: float = 0.15
    n_mass_min: int = 50
    n_mass_bin_min: int = 20
    completeness_min_for_physical: float = 0.50
    hst_lower_ms_min_span_msun: float = 0.15

    # Approximate ACS extinction coefficients used only if final coefficients are absent.
    # For a final paper, replace by a dedicated extinction-law calculation for the exact filters.
    A_F606W_over_EBV_default: float = 2.87
    A_F814W_over_EBV_default: float = 1.84

    make_plots: bool = False
    download_mast: bool = False
    download_gaia_quality: bool = False
    strict: bool = False

    def resolve(self, p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        p = Path(p)
        if p.is_absolute():
            return p
        return self.root / p


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def setup_logging(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out / "pipeline.log", mode="w", encoding="utf-8"),
        ],
    )


def read_csv_optional(path: Optional[Path], name: str, required: bool = False) -> Optional[pd.DataFrame]:
    if path is None:
        if required:
            raise FileNotFoundError(f"Required {name} path is None")
        return None
    path = Path(path)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required {name} not found: {path}")
        logging.warning("Optional %s not found: %s", name, path)
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        if required:
            raise
        logging.warning("Could not read optional %s at %s: %s", name, path, exc)
        return None
    logging.info("Loaded %-28s rows=%d cols=%d path=%s", name, len(df), len(df.columns), path)
    return df


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logging.info("Wrote %s rows=%d", path, len(df))


def finite_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def robust_mad_sigma(x: Sequence[float]) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad == 0:
        return float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(1.4826 * mad)


def bootstrap_ci(values: Sequence[float], func=np.median, n_boot: int = 2000, seed: int = RNG_DEFAULT) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = np.array([func(rng.choice(arr, size=arr.size, replace=True)) for _ in range(n_boot)])
    return float(func(arr)), float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def equal_number_edges(r: Sequence[float], n_bins: int) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return np.array([0.0, 1.0])
    qs = np.linspace(0, 1, min(n_bins, max(1, r.size)) + 1)
    edges = np.quantile(r, qs)
    edges[0] = max(0.0, edges[0] - 1e-10)
    edges[-1] = edges[-1] + 1e-10
    edges = np.unique(edges)
    if edges.size < 2:
        edges = np.array([max(0.0, np.min(r)-1e-8), np.max(r)+1e-8])
    return edges


def digitize_bins(x: Sequence[float], edges: Sequence[float]) -> np.ndarray:
    return np.clip(np.digitize(np.asarray(x), np.asarray(edges)) - 1, 0, len(edges) - 2)


def weighted_quantile(values: Sequence[float], quantiles: Sequence[float], weights: Optional[Sequence[float]] = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    mask = np.isfinite(values)
    if weights is None:
        return np.nanquantile(values[mask], q)
    weights = np.asarray(weights, dtype=float)
    mask &= np.isfinite(weights) & (weights >= 0)
    if mask.sum() == 0:
        return np.full_like(q, np.nan, dtype=float)
    sorter = np.argsort(values[mask])
    v = values[mask][sorter]
    w = weights[mask][sorter]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return np.nanquantile(v, q)
    return np.interp(q, cw / cw[-1], v)


def safe_log10(x: Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.where(arr > 0, np.log10(arr), np.nan)


def first_present(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    new = []
    for c in df.columns:
        cc = str(c).strip().replace(" ", "_").replace("-", "_")
        cc = re.sub(r"[^0-9a-zA-Z_]+", "", cc)
        new.append(cc)
    out = df.copy()
    out.columns = new
    return out


# -----------------------------------------------------------------------------
# Input discovery and metadata
# -----------------------------------------------------------------------------

def discover_file(root: Path, explicit: Optional[Path], patterns: Sequence[str]) -> Optional[Path]:
    if explicit is not None:
        p = explicit if explicit.is_absolute() else root / explicit
        if p.exists():
            return p
    for pat in patterns:
        hits = sorted(root.glob(pat))
        if hits:
            return hits[0]
    return None


def load_cluster_params(cfg: PipelineConfig) -> Dict[str, float]:
    lit = read_csv_optional(cfg.resolve(cfg.literature_params), "literature_params", required=True)
    row = lit.iloc[0].to_dict()
    params = {k: row[k] for k in row}
    # Conservative fallbacks
    params.setdefault("distance_kpc", 7.5)
    params.setdefault("distance_err_kpc", np.nan)
    params.setdefault("rv_kms", np.nan)
    params.setdefault("feh", np.nan)
    params.setdefault("age_gyr", np.nan)
    params.setdefault("ebv", np.nan)
    params.setdefault("A_G", np.nan)
    params.setdefault("E_BP_RP", np.nan)
    params.setdefault("ra0_deg", np.nan)
    params.setdefault("dec0_deg", np.nan)
    return params


def build_layer_manifest(cfg: PipelineConfig, params: Dict[str, float]) -> pd.DataFrame:
    iso_path = discover_file(cfg.root, cfg.official_isochrone, [
        "*official*iso*.csv", "*PARSEC*FSR*1716*.csv", "*MIST*FSR*1716*.csv", "*BaSTI*FSR*1716*.csv",
        "isochrones/*FSR*1716*.csv", "isochrones/*.csv"
    ])
    hst_path = discover_file(cfg.root, cfg.hst_photometry, [
        "*MGCS*FSR*1716*phot*.csv", "*FSR*1716*MGCS*phot*.csv", "hst/*FSR*1716*.csv", "mgcs/*FSR*1716*.csv",
        "*HST*FSR*1716*phot*.csv", "*FSR1716*HST*phot*.csv"
    ])
    ast_path = discover_file(cfg.root, cfg.hst_artificial_stars, [
        "*MGCS*FSR*1716*artificial*.csv", "*FSR*1716*AST*.csv", "*artificial*FSR*1716*.csv", "hst/*artificial*.csv", "mgcs/*artificial*.csv"
    ])
    pm_path = discover_file(cfg.root, cfg.hst_gaia_pm, [
        "*MGCS*FSR*1716*pm*.csv", "*Gaia*HST*FSR*1716*pm*.csv", "*absolute*pm*FSR*1716*.csv", "mgcs/*pm*.csv"
    ])
    control_path = discover_file(cfg.root, cfg.control_fields, [
        "*control*field*FSR*1716*.csv", "control_fields/*.csv", "*offset*field*FSR*1716*.csv"
    ])

    rows = [
        dict(layer="Gaia source catalogue", status="present" if cfg.resolve(cfg.gaia_catalogue).exists() else "missing", path=str(cfg.resolve(cfg.gaia_catalogue)), claim_impact="structural/kinematic Gaia constraints"),
        dict(layer="Literature cluster parameters", status="present" if cfg.resolve(cfg.literature_params).exists() else "missing", path=str(cfg.resolve(cfg.literature_params)), claim_impact="distance, reddening, RV context"),
        dict(layer="External cluster parameters", status="present" if cfg.resolve(cfg.external_params).exists() else "missing", path=str(cfg.resolve(cfg.external_params)), claim_impact="external validation/context only"),
        dict(layer="Seed isochrone", status="present" if cfg.resolve(cfg.seed_isochrone).exists() else "missing", path=str(cfg.resolve(cfg.seed_isochrone)), claim_impact="diagnostic only unless official"),
        dict(layer="Official PARSEC/MIST/BaSTI isochrone", status="present" if iso_path else "not_found_locally", path=str(iso_path) if iso_path else "", claim_impact="required for physical mass assignment"),
        dict(layer="Gaia-derived completeness grid", status="present" if cfg.resolve(cfg.completeness_grid).exists() else "missing", path=str(cfg.resolve(cfg.completeness_grid)), claim_impact="diagnostic unless physical_flag=1"),
        dict(layer="HST/MGCS deep lower-MS photometry", status="present" if hst_path else "not_found_locally", path=str(hst_path) if hst_path else "", claim_impact="required to move beyond Gaia-evolved-star mass baseline"),
        dict(layer="HST/MGCS artificial-star completeness", status="present" if ast_path else "not_found_locally", path=str(ast_path) if ast_path else "", claim_impact="required for physical mass-function slopes"),
        dict(layer="Gaia+HST absolute PM catalogue", status="present" if pm_path else "not_found_locally", path=str(pm_path) if pm_path else "", claim_impact="improves systemic PM and PM membership validation"),
        dict(layer="Real offset/control fields", status="present" if control_path else "not_found_locally", path=str(control_path) if control_path else "", claim_impact="required for control-field-validated rotation/tail claims"),
    ]
    mf = pd.DataFrame(rows)
    return mf


# -----------------------------------------------------------------------------
# Remote harvesters - optional and deliberately non-critical
# -----------------------------------------------------------------------------

def fetch_gaia_dr3_quality(cfg: PipelineConfig, params: Dict[str, float], radius_deg: float = 0.12) -> Optional[Path]:
    """Query Gaia DR3 quality columns. Requires astropy+astroquery and internet.

    Writes gaia_dr3_quality_query.csv. The pipeline can later merge this by source_id.
    """
    try:
        from astroquery.gaia import Gaia  # type: ignore
    except Exception as exc:
        logging.warning("astroquery.gaia unavailable; skipping Gaia DR3 remote quality query: %s", exc)
        return None

    adql_path = cfg.resolve(cfg.gaia_adql_template)
    if adql_path.exists():
        adql = adql_path.read_text(encoding="utf-8", errors="replace")
    else:
        adql = """
        SELECT source_id, ra, dec, parallax, parallax_error,
               pmra, pmra_error, pmdec, pmdec_error, pmra_pmdec_corr,
               phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp,
               ruwe, visibility_periods_used, astrometric_params_solved, duplicated_source,
               phot_bp_rp_excess_factor, phot_g_mean_flux_over_error,
               phot_bp_mean_flux_over_error, phot_rp_mean_flux_over_error
        FROM gaiadr3.gaia_source
        WHERE 1 = CONTAINS(
          POINT('ICRS', ra, dec),
          CIRCLE('ICRS', <RA0>, <DEC0>, <RADIUS_DEG>)
        )
        """
    adql = adql.replace("<RA0>", f"{float(params['ra0_deg']):.8f}")
    adql = adql.replace("<DEC0>", f"{float(params['dec0_deg']):.8f}")
    adql = adql.replace("<RADIUS_DEG>", f"{radius_deg:.6f}")
    logging.info("Submitting Gaia DR3 ADQL quality query with radius %.4f deg", radius_deg)
    job = Gaia.launch_job_async(adql, dump_to_file=False)
    tab = job.get_results()
    df = tab.to_pandas()
    out = cfg.out / "remote_gaia_dr3_quality.csv"
    write_table(df, out)
    return out


def query_mgcs_hst_observations(cfg: PipelineConfig, params: Dict[str, float]) -> Optional[Path]:
    """Query MAST observation metadata for HST program 17435 around FSR 1716.

    This does not download heavy images by default. It writes metadata and product tables.
    Requires astropy+astroquery and internet.
    """
    try:
        from astroquery.mast import Observations  # type: ignore
        from astropy.coordinates import SkyCoord  # type: ignore
        import astropy.units as u  # type: ignore
    except Exception as exc:
        logging.warning("astroquery.mast/astropy unavailable; skipping MAST MGCS query: %s", exc)
        return None

    coord = SkyCoord(float(params["ra0_deg"]), float(params["dec0_deg"]), unit=(u.deg, u.deg), frame="icrs")
    logging.info("Querying MAST HST observations around FSR1716, proposal_id=17435")
    obs = Observations.query_criteria(
        coordinates=coord,
        radius=5.0 * u.arcmin,
        obs_collection="HST",
        proposal_id="17435",
    )
    obs_df = obs.to_pandas() if len(obs) else pd.DataFrame()
    obs_out = cfg.out / "remote_mast_mgcs_hst_observations.csv"
    write_table(obs_df, obs_out)

    if len(obs):
        products = Observations.get_product_list(obs)
        prod_df = products.to_pandas() if len(products) else pd.DataFrame()
        prod_out = cfg.out / "remote_mast_mgcs_hst_products.csv"
        write_table(prod_df, prod_out)
    return obs_out


# -----------------------------------------------------------------------------
# Gaia diagnostics
# -----------------------------------------------------------------------------

def load_and_prepare_gaia(cfg: PipelineConfig, params: Dict[str, float]) -> pd.DataFrame:
    df = read_csv_optional(cfg.resolve(cfg.gaia_catalogue), "gaia_catalogue", required=True)
    df = normalize_column_names(df)
    required = ["source_id", "x_deg", "y_deg", "pmra_masyr", "pmdec_masyr", "g_mag", "bp_rp", "qflag", "memberprob"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Gaia catalogue is missing required columns: {missing}")
    for c in df.columns:
        if c != "source_id":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["R_deg"] = np.sqrt(df["x_deg"] ** 2 + df["y_deg"] ** 2)
    df["theta_rad"] = np.arctan2(df["y_deg"], df["x_deg"])
    df["R_pc"] = df["R_deg"] * DEG_TO_RAD * float(params["distance_kpc"]) * 1000.0
    df["primary"] = (df["memberprob"] >= cfg.pmin_primary) & (df["qflag"] >= cfg.qmin_primary)

    # Absolute Gaia proxy
    D_pc = float(params["distance_kpc"]) * 1000.0
    DM = 5.0 * np.log10(D_pc / 10.0)
    A_G = float(params.get("A_G", np.nan))
    E_BP_RP = float(params.get("E_BP_RP", np.nan))
    df["G_abs"] = df["g_mag"] - DM - A_G
    df["BP_RP_0"] = df["bp_rp"] - E_BP_RP
    return df


def merge_gaia_quality_if_available(cfg: PipelineConfig, gaia: pd.DataFrame) -> pd.DataFrame:
    quality_path = cfg.out / "remote_gaia_dr3_quality.csv"
    if not quality_path.exists():
        local = discover_file(cfg.root, None, ["*gaia*quality*.csv", "*GaiaDR3*quality*.csv"])
        quality_path = local if local else quality_path
    if quality_path.exists():
        q = read_csv_optional(quality_path, "gaia_quality", required=False)
        if q is not None and "source_id" in q.columns:
            q = normalize_column_names(q)
            # Avoid duplicate coordinate/PM columns unless they are quality-specific.
            keep = ["source_id"] + [c for c in q.columns if c not in gaia.columns and c != "source_id"]
            merged = gaia.merge(q[keep], on="source_id", how="left")
            logging.info("Merged Gaia DR3 optional quality columns: +%d columns", len(keep) - 1)
            return merged
    logging.info("No Gaia DR3 optional quality file merged")
    return gaia


def select_primary_kinematic(gaia: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    prim = gaia.loc[gaia["primary"]].copy()
    for c in ["pmra_masyr", "pmdec_masyr"]:
        prim = prim[np.isfinite(prim[c])]
    if len(prim) == 0:
        raise ValueError("No primary members after Pmem/qflag selection")
    mu0_ra = np.nanmedian(prim["pmra_masyr"])
    mu0_dec = np.nanmedian(prim["pmdec_masyr"])
    dra = prim["pmra_masyr"] - mu0_ra
    ddec = prim["pmdec_masyr"] - mu0_dec
    scale = np.sqrt(robust_mad_sigma(dra) ** 2 + robust_mad_sigma(ddec) ** 2)
    if not np.isfinite(scale) or scale <= 0:
        scale = np.nanstd(np.sqrt(dra**2 + ddec**2))
    keep = np.sqrt(dra ** 2 + ddec ** 2) <= cfg.pm_clip_sigma * scale
    kin = prim.loc[keep].copy()
    kin.attrs["mu0_ra"] = float(np.nanmedian(kin["pmra_masyr"]))
    kin.attrs["mu0_dec"] = float(np.nanmedian(kin["pmdec_masyr"]))
    return kin


def add_pm_components(df: pd.DataFrame, params: Dict[str, float], mu0: Tuple[float, float]) -> pd.DataFrame:
    out = df.copy()
    dra = out["pmra_masyr"] - mu0[0]
    ddec = out["pmdec_masyr"] - mu0[1]
    th = out["theta_rad"]
    out["muR_masyr_raw"] = dra * np.cos(th) + ddec * np.sin(th)
    out["muT_masyr"] = -dra * np.sin(th) + ddec * np.cos(th)
    D = float(params["distance_kpc"])
    vlos = float(params.get("rv_kms", np.nan))
    if np.isfinite(vlos):
        Rrad = out["R_deg"] * DEG_TO_RAD
        muR_persp = -vlos / (KMS_PER_MASYR_KPC * D) * Rrad
    else:
        muR_persp = 0.0
    out["muR_perspective_masyr"] = muR_persp
    out["muR_masyr"] = out["muR_masyr_raw"] - muR_persp
    out["vR_kms"] = out["muR_masyr"] * KMS_PER_MASYR_KPC * D
    out["vT_kms"] = out["muT_masyr"] * KMS_PER_MASYR_KPC * D

    # Approximate uncertainty propagation if errors exist.
    era = first_present(out.columns, ["pmrae_masyr", "pmra_error", "pmra_error_masyr"])
    edec = first_present(out.columns, ["pmdece_masyr", "pmdec_error", "pmdec_error_masyr"])
    corr = first_present(out.columns, ["pmcorr", "pmra_pmdec_corr"])
    if era and edec:
        sig_ra2 = out[era] ** 2
        sig_dec2 = out[edec] ** 2
        cov = out[corr] * out[era] * out[edec] if corr else 0.0
        c = np.cos(th)
        s = np.sin(th)
        out["e_muR_masyr"] = np.sqrt(np.maximum(c**2 * sig_ra2 + s**2 * sig_dec2 + 2*c*s*cov, 0))
        out["e_muT_masyr"] = np.sqrt(np.maximum(s**2 * sig_ra2 + c**2 * sig_dec2 - 2*s*c*cov, 0))
    else:
        out["e_muR_masyr"] = np.nan
        out["e_muT_masyr"] = np.nan
    return out


def structural_diagnostics(gaia: pd.DataFrame, kin: pd.DataFrame, params: Dict[str, float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    prim = gaia.loc[gaia["primary"]].copy()
    r = prim["R_deg"].to_numpy(float)
    qs = weighted_quantile(r, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    D = float(params["distance_kpc"])
    x = prim["x_deg"].to_numpy(float)
    y = prim["y_deg"].to_numpy(float)
    w = prim["memberprob"].fillna(1.0).to_numpy(float)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    xcen = np.average(x, weights=w)
    ycen = np.average(y, weights=w)
    X = np.vstack([x - xcen, y - ycen])
    C = np.cov(X, aweights=w)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    ell = 1.0 - math.sqrt(max(vals[1], 0) / max(vals[0], 1e-30)) if vals[0] > 0 else np.nan
    pa = (math.degrees(math.atan2(vecs[1, 0], vecs[0, 0])) + 360.0) % 180.0

    # Density profile in equal-number bins
    edges = equal_number_edges(r, 10)
    rows = []
    for j in range(len(edges)-1):
        lo, hi = edges[j], edges[j+1]
        m = (r >= lo) & (r < hi)
        area = math.pi * (hi**2 - lo**2) * 3600.0  # arcmin^2
        rows.append(dict(bin=j+1, r_min_deg=lo, r_max_deg=hi, r_mid_deg=0.5*(lo+hi), N=int(m.sum()), density_arcmin2=m.sum()/area if area>0 else np.nan))
    dens = pd.DataFrame(rows)
    central = dens["density_arcmin2"].iloc[0] if len(dens) else np.nan
    outer = np.nanmedian(dens["density_arcmin2"].tail(max(2, len(dens)//3))) if len(dens) else np.nan
    half = outer + 0.5 * (central - outer) if np.isfinite(central) and np.isfinite(outer) else np.nan
    rc_proxy = np.nan
    if np.isfinite(half) and len(dens):
        idx = np.where(dens["density_arcmin2"].to_numpy() <= half)[0]
        rc_proxy = float(dens["r_mid_deg"].iloc[idx[0]]) if idx.size else np.nan
    rlim_proxy = np.nan
    if np.isfinite(outer) and len(dens):
        idx = np.where(dens["density_arcmin2"].to_numpy() <= 1.2 * outer)[0]
        rlim_proxy = float(dens["r_mid_deg"].iloc[idx[0]]) if idx.size else np.nan

    # Outer candidates beyond R90
    R90 = float(qs[4])
    outer_cand = prim[prim["R_deg"] > R90]
    theta = outer_cand["theta_rad"].to_numpy(float)
    if len(theta):
        ray = np.sqrt(np.sum(np.cos(theta))**2 + np.sum(np.sin(theta))**2) / len(theta)
        pray = math.exp(-len(theta)*ray*ray)
        tail_pa = (math.degrees(math.atan2(np.sum(np.sin(theta)), np.sum(np.cos(theta)))) + 360) % 180
    else:
        ray, pray, tail_pa = np.nan, np.nan, np.nan

    # Approximate center RA/Dec diagnostic
    ra0 = float(params.get("ra0_deg", np.nan))
    dec0 = float(params.get("dec0_deg", np.nan))
    # x is assumed tangent-plane offset in deg along RA*cos(dec); invert approximately.
    ra_proxy = ra0 + xcen / max(math.cos(math.radians(dec0)), 1e-6) if np.isfinite(dec0) else np.nan
    dec_proxy = dec0 + ycen if np.isfinite(dec0) else np.nan

    summary = pd.DataFrame([dict(
        N_raw=len(gaia), N_primary=len(prim), N_kin=len(kin),
        mu0_ra_masyr=kin.attrs.get("mu0_ra", np.nan), mu0_dec_masyr=kin.attrs.get("mu0_dec", np.nan),
        R10_deg=qs[0], R25_deg=qs[1], R50_deg=qs[2], R75_deg=qs[3], R90_deg=qs[4], R95_deg=qs[5], Rmax_deg=np.nanmax(r),
        R50_pc=qs[2]*DEG_TO_RAD*D*1000, R90_pc=qs[4]*DEG_TO_RAD*D*1000,
        x_centroid_deg=xcen, y_centroid_deg=ycen, gaia_proxy_ra_deg=ra_proxy, gaia_proxy_dec_deg=dec_proxy,
        ellipticity=ell, PA_deg=pa, Rc_proxy_deg=rc_proxy, Rlim_proxy_deg=rlim_proxy,
        outer_candidates_beyond_R90=len(outer_cand), outer_candidate_fraction=len(outer_cand)/len(prim) if len(prim) else np.nan,
        Rayleigh_R=ray, Rayleigh_p=pray, candidate_tail_PA_deg=tail_pa,
    )])
    return summary, dens


def pm_dispersion_profile(kin: pd.DataFrame, params: Dict[str, float], n_bins: int) -> pd.DataFrame:
    edges = equal_number_edges(kin["R_deg"], n_bins)
    rows = []
    D = float(params["distance_kpc"])
    for j in range(len(edges)-1):
        m = (kin["R_deg"] >= edges[j]) & (kin["R_deg"] < edges[j+1])
        sub = kin.loc[m]
        if len(sub) < 3:
            continue
        sigR_obs = robust_mad_sigma(sub["muR_masyr"])
        sigT_obs = robust_mad_sigma(sub["muT_masyr"])
        eR = np.nanmedian(sub["e_muR_masyr"]) if "e_muR_masyr" in sub else np.nan
        eT = np.nanmedian(sub["e_muT_masyr"]) if "e_muT_masyr" in sub else np.nan
        sigR_int = math.sqrt(max(sigR_obs**2 - (eR if np.isfinite(eR) else 0.0)**2, 0.0))
        sigT_int = math.sqrt(max(sigT_obs**2 - (eT if np.isfinite(eT) else 0.0)**2, 0.0))
        sigPM = math.sqrt(0.5*(sigR_int**2 + sigT_int**2))
        beta = 1.0 - (sigT_int**2 / sigR_int**2) if sigR_int > 0 else np.nan
        rows.append(dict(
            bin=j+1, r_min_deg=edges[j], r_max_deg=edges[j+1], Rmid_deg=float(np.nanmedian(sub["R_deg"])),
            N=len(sub), sigmaR_obs_masyr=sigR_obs, sigmaT_obs_masyr=sigT_obs,
            eR_med_masyr=eR, eT_med_masyr=eT,
            sigmaR_int_masyr=sigR_int, sigmaT_int_masyr=sigT_int, sigmaPM_int_masyr=sigPM,
            sigmaPM_int_kms=sigPM*KMS_PER_MASYR_KPC*D,
            beta_PM=beta,
            reliable=bool(sigR_int > 0 and sigT_int > 0 and len(sub) >= 10),
        ))
    return pd.DataFrame(rows)


def rotation_diagnostics(kin: pd.DataFrame, params: Dict[str, float], cfg: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    edges = equal_number_edges(kin["R_deg"], cfg.n_radial_bins)
    rows = []
    for j in range(len(edges)-1):
        m = (kin["R_deg"] >= edges[j]) & (kin["R_deg"] < edges[j+1])
        sub = kin.loc[m]
        if len(sub) < 3:
            continue
        medT, loT, hiT = bootstrap_ci(sub["muT_masyr"], np.median, cfg.n_bootstrap, cfg.seed + j)
        rows.append(dict(bin=j+1, r_min_deg=edges[j], r_max_deg=edges[j+1], Rmid_deg=float(np.nanmedian(sub["R_deg"])),
                         N=len(sub), muT_med_masyr=medT, muT_ci025=loT, muT_ci975=hiT,
                         abs_muT_med_masyr=abs(medT)))
    prof = pd.DataFrame(rows)
    if len(prof) == 0:
        summ = pd.DataFrame([dict(rotation_flag="failed_no_bins")])
        return summ, prof, pd.DataFrame()

    idx = int(np.nanargmax(np.abs(prof["muT_med_masyr"])))
    vpeak = float(abs(prof["muT_med_masyr"].iloc[idx]))
    signed = float(prof["muT_med_masyr"].iloc[idx])
    rpeak = float(prof["Rmid_deg"].iloc[idx])
    se = 0.5*(prof["muT_ci975"].iloc[idx] - prof["muT_ci025"].iloc[idx]) / 1.96 if np.isfinite(prof["muT_ci975"].iloc[idx]) else np.nan
    snr = vpeak / se if np.isfinite(se) and se > 0 else np.nan

    # Null tests: recompute peak absolute median in equal-number bins.
    R = kin["R_deg"].to_numpy(float)
    muT = kin["muT_masyr"].to_numpy(float)
    theta = kin["theta_rad"].to_numpy(float)
    bins = digitize_bins(R, edges)

    def peak_from_values(vals: np.ndarray) -> float:
        meds = []
        for j in range(len(edges)-1):
            vv = vals[bins == j]
            if vv.size >= 3:
                meds.append(np.nanmedian(vv))
        if not meds:
            return np.nan
        return float(np.nanmax(np.abs(meds)))

    sign_peaks = []
    angle_peaks = []
    amp_ra = (kin["pmra_masyr"] - kin.attrs.get("mu0_ra", np.nan)).to_numpy(float)
    amp_dec = (kin["pmdec_masyr"] - kin.attrs.get("mu0_dec", np.nan)).to_numpy(float)
    amp = np.sqrt(amp_ra**2 + amp_dec**2)
    for _ in range(cfg.n_bootstrap):
        signs = rng.choice([-1, 1], size=len(muT))
        sign_peaks.append(peak_from_values(muT * signs))
        rand_angle = rng.uniform(-np.pi, np.pi, size=len(theta))
        # Construct random residual PM vectors preserving amplitude, project onto true tangential basis.
        rand_pmra = amp * np.cos(rand_angle)
        rand_pmdec = amp * np.sin(rand_angle)
        rand_muT = -rand_pmra * np.sin(theta) + rand_pmdec * np.cos(theta)
        angle_peaks.append(peak_from_values(rand_muT))
    sign_peaks = np.asarray(sign_peaks)
    angle_peaks = np.asarray(angle_peaks)
    p_sign = (1 + np.sum(sign_peaks >= vpeak)) / (len(sign_peaks) + 1)
    p_angle = (1 + np.sum(angle_peaks >= vpeak)) / (len(angle_peaks) + 1)

    # BIC models: M0 forced zero tangential/radial means, M1 constant tangential mean, M2 tangential+radial means.
    def bic_gaussian(resid: np.ndarray, k: int) -> float:
        resid = resid[np.isfinite(resid)]
        n = len(resid)
        if n == 0:
            return np.nan
        s2 = np.nanvar(resid, ddof=0)
        s2 = max(s2, 1e-12)
        lnL = -0.5 * n * (np.log(2*np.pi*s2) + 1.0)
        return k * np.log(n) - 2 * lnL

    yT = kin["muT_masyr"].to_numpy(float)
    yR = kin["muR_masyr"].to_numpy(float)
    bic0 = bic_gaussian(yT, 0)
    muT_hat = np.nanmedian(yT)
    bic1 = bic_gaussian(yT - muT_hat, 1)
    muR_hat = np.nanmedian(yR)
    bic2 = bic_gaussian(np.r_[yT - muT_hat, yR - muR_hat], 2)
    models = pd.DataFrame([
        dict(model="M0_no_rotation", k=0, BIC=bic0, deltaBIC_vs_M0=0.0),
        dict(model="M1_constant_tangential", k=1, BIC=bic1, deltaBIC_vs_M0=bic0-bic1),
        dict(model="M2_tangential_plus_radial", k=2, BIC=bic2, deltaBIC_vs_M0=bic0-bic2),
    ])

    D = float(params["distance_kpc"])
    sig_global = math.sqrt(0.5*(robust_mad_sigma(yT)**2 + robust_mad_sigma(yR)**2))
    rotation_flag = "robust_rotation_candidate" if (p_sign < 0.01 and p_angle < 0.01 and (bic0-bic1) > 6) else "weak_asymmetry_not_detection"
    summ = pd.DataFrame([dict(
        Vrot_peak_masyr=vpeak, Vrot_signed_peak_masyr=signed, Rpeak_deg=rpeak,
        Vrot_peak_kms=vpeak*KMS_PER_MASYR_KPC*D, bootstrap_SE_masyr=se, SNR_bootstrap=snr,
        sigmaPM_global_masyr=sig_global, sigmaPM_global_kms=sig_global*KMS_PER_MASYR_KPC*D,
        Vrot_over_sigma=vpeak/sig_global if sig_global > 0 else np.nan,
        sign_flip_p=p_sign, angle_scramble_p=p_angle,
        deltaBIC_M1_vs_M0=float(bic0-bic1), deltaBIC_M2_vs_M0=float(bic0-bic2),
        rotation_flag=rotation_flag,
    )])
    return summ, prof, models


# -----------------------------------------------------------------------------
# CMD, luminosity, isochrone, HST mass-function diagnostics
# -----------------------------------------------------------------------------

def luminosity_segregation(gaia: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    prim = gaia.loc[gaia["primary"] & np.isfinite(gaia["g_mag"])].copy()
    if len(prim) < 10:
        return pd.DataFrame([dict(diagnostic="Gaia_G", status="insufficient", N=len(prim))])
    medG = np.nanmedian(prim["g_mag"])
    bright = prim[prim["g_mag"] <= medG]
    faint = prim[prim["g_mag"] > medG]
    def r50(df):
        return float(np.nanmedian(df["R_deg"])) if len(df) else np.nan
    R50b, R50f = r50(bright), r50(faint)
    S = math.log10(R50f / R50b) if R50b > 0 and R50f > 0 else np.nan
    rng = np.random.default_rng(cfg.seed)
    boot = []
    for _ in range(cfg.n_bootstrap):
        b = prim.sample(len(prim), replace=True, random_state=int(rng.integers(0, 2**31-1)))
        med = np.nanmedian(b["g_mag"])
        bb = b[b["g_mag"] <= med]
        ff = b[b["g_mag"] > med]
        rb, rf = r50(bb), r50(ff)
        boot.append(math.log10(rf/rb) if rb > 0 and rf > 0 else np.nan)
    boot = np.asarray(boot)
    se = np.nanstd(boot, ddof=1)

    # Permutation test: shuffle bright/faint labels; statistic abs(log R50 ratio)
    obs_abs = abs(S)
    labels = np.r_[np.zeros(len(bright), dtype=int), np.ones(len(faint), dtype=int)]
    RR = prim["R_deg"].to_numpy(float)
    perm = []
    for _ in range(cfg.n_bootstrap):
        lp = rng.permutation(labels)
        rb = np.nanmedian(RR[lp == 0])
        rf = np.nanmedian(RR[lp == 1])
        perm.append(abs(math.log10(rf/rb)) if rb > 0 and rf > 0 else np.nan)
    p = (1 + np.nansum(np.asarray(perm) >= obs_abs)) / (np.sum(np.isfinite(perm)) + 1)
    return pd.DataFrame([dict(
        diagnostic="Gaia_G_luminosity_segregation", N=len(prim), N_bright=len(bright), N_faint=len(faint),
        R50_bright_deg=R50b, R50_faint_deg=R50f, Sseg_log_R50_faint_over_bright=S,
        SE_bootstrap=se, ci025=np.nanpercentile(boot, 2.5), ci975=np.nanpercentile(boot, 97.5), p_perm=p,
        interpretation="significant" if p < 0.05 else "not_significant"
    )])



def detect_isochrone_family(path: Optional[Path], df: Optional[pd.DataFrame]) -> str:
    # Identify family; MIST .iso.cmd contains "cmd", so MIST must be checked before generic CMD/PARSEC.
    if path is None or df is None:
        return "missing"
    name = path.name.lower()
    text = " ".join(map(str, df.columns)).lower()
    sample_text = ""
    if len(df):
        sample_text = " ".join(map(str, df.iloc[:min(5, len(df))].astype(str).values.ravel())).lower()
    hay = name + " " + text + " " + sample_text
    if "not_official" in hay or "approximate_old_metalpoor_seed" in hay or "seed" in hay:
        return "seed_not_official"
    if "mist" in hay or "eep" in hay or "initial_mass" in hay or "star_mass" in hay:
        return "MIST_official_candidate"
    if "basti" in hay:
        return "BaSTI_official_candidate"
    if "parsec" in hay or "cmd" in hay or ("logage" in hay and "mh" in hay):
        return "PARSEC_or_CMD_official_candidate"
    return "unknown_maybe_official_needs_metadata"

def load_isochrone_any(path: Optional[Path]) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    if path is None or not Path(path).exists():
        return None, dict(status="missing", family="missing", official=False)
    # Try CSV first; many official tables are whitespace separated, so fallback.
    try:
        df = pd.read_csv(path, comment="#")
    except Exception:
        df = pd.read_csv(path, delim_whitespace=True, comment="#")
    df = normalize_column_names(df)
    family = detect_isochrone_family(Path(path), df)
    official = family not in {"missing", "seed_not_official", "unknown_maybe_official_needs_metadata"}
    return df, dict(status="present", family=family, official=official, path=str(path))


def infer_iso_columns(iso: pd.DataFrame, phot_system: str = "gaia") -> Dict[str, Optional[str]]:
    mass = first_present(iso.columns, [
        "mass_Msun", "Mass", "mass", "star_mass", "initial_mass", "Mini", "M_ini", "Mact", "M_current", "star_mass_Msun"
    ])
    if phot_system.lower() == "gaia":
        mag1 = first_present(iso.columns, ["G_abs", "G", "Gaia_G", "Gmag", "G_mean", "phot_g_mean_mag", "Gaia_DR3_G", "G_BPbrighter"])
        color = first_present(iso.columns, ["BP_RP", "bp_rp", "Gaia_BP_RP", "G_BP_G_RP", "BPRP"])
        mag2 = None
        bp = first_present(iso.columns, ["BP", "Gaia_BP", "G_BP", "phot_bp_mean_mag"])
        rp = first_present(iso.columns, ["RP", "Gaia_RP", "G_RP", "phot_rp_mean_mag"])
        if color is None and bp and rp:
            iso["__BP_RP_from_cols"] = pd.to_numeric(iso[bp], errors="coerce") - pd.to_numeric(iso[rp], errors="coerce")
            color = "__BP_RP_from_cols"
        return dict(mass=mass, mag1=mag1, mag2=mag2, color=color, bp=bp, rp=rp)
    # HST ACS/WFC or WFC3 optical
    f606w = first_present(iso.columns, [
        "F606W", "ACS_WFC_F606W", "HST_ACS_WFC_F606W", "WFC3_UVIS_F606W", "HST_WFC3_UVIS_F606W",
        "HST_ACS_WFC_F606W_VEGA", "F606Wmag", "mag_F606W"
    ])
    f814w = first_present(iso.columns, [
        "F814W", "ACS_WFC_F814W", "HST_ACS_WFC_F814W", "WFC3_UVIS_F814W", "HST_WFC3_UVIS_F814W",
        "HST_ACS_WFC_F814W_VEGA", "F814Wmag", "mag_F814W"
    ])
    return dict(mass=mass, F606W=f606w, F814W=f814w)


def match_isochrone_2d(stars: pd.DataFrame, iso: pd.DataFrame, x_col: str, y_col: str, iso_x_col: str, iso_y_col: str, mass_col: str) -> pd.DataFrame:
    out = stars.copy()
    sx = pd.to_numeric(out[x_col], errors="coerce").to_numpy(float)
    sy = pd.to_numeric(out[y_col], errors="coerce").to_numpy(float)
    ix = pd.to_numeric(iso[iso_x_col], errors="coerce").to_numpy(float)
    iy = pd.to_numeric(iso[iso_y_col], errors="coerce").to_numpy(float)
    im = pd.to_numeric(iso[mass_col], errors="coerce").to_numpy(float)
    mask_iso = np.isfinite(ix) & np.isfinite(iy) & np.isfinite(im)
    mask_star = np.isfinite(sx) & np.isfinite(sy)
    out["iso_mass_Msun"] = np.nan
    out["iso_cmd_distance"] = np.nan
    if mask_iso.sum() == 0 or mask_star.sum() == 0:
        return out
    pts = np.vstack([ix[mask_iso], iy[mask_iso]]).T
    q = np.vstack([sx[mask_star], sy[mask_star]]).T
    if cKDTree is not None:
        tree = cKDTree(pts)
        dist, idx = tree.query(q, k=1)
    else:  # pragma: no cover
        dist = []
        idx = []
        for qq in q:
            dd = np.sum((pts - qq)**2, axis=1)
            ii = int(np.argmin(dd))
            idx.append(ii); dist.append(math.sqrt(dd[ii]))
        dist = np.asarray(dist); idx = np.asarray(idx)
    mass_vals = im[mask_iso][idx]
    out.loc[mask_star, "iso_mass_Msun"] = mass_vals
    out.loc[mask_star, "iso_cmd_distance"] = dist
    return out


def gaia_isochrone_diagnostics(gaia: pd.DataFrame, cfg: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    official_path = discover_file(cfg.root, cfg.official_isochrone, [
        "*official*iso*.csv", "*PARSEC*FSR*1716*.csv", "*MIST*FSR*1716*.csv", "*BaSTI*FSR*1716*.csv", "isochrones/*.csv"
    ])
    seed_path = cfg.resolve(cfg.seed_isochrone)
    iso_path = official_path if official_path else seed_path
    iso, meta = load_isochrone_any(iso_path)
    if iso is None:
        return pd.DataFrame([dict(status="missing_isochrone")]), gaia
    cols = infer_iso_columns(iso, "gaia")
    prim = gaia.loc[gaia["primary"] & np.isfinite(gaia["G_abs"]) & np.isfinite(gaia["BP_RP_0"])].copy()
    if not cols.get("mass") or not cols.get("mag1") or not cols.get("color"):
        return pd.DataFrame([dict(status="isochrone_columns_not_recognized", family=meta["family"], official=meta["official"], path=meta.get("path"))]), gaia
    matched = match_isochrone_2d(prim, iso, "G_abs", "BP_RP_0", cols["mag1"], cols["color"], cols["mass"])
    vals = matched["iso_mass_Msun"].dropna().to_numpy(float)
    mass_baseline = float(np.nanmax(vals) - np.nanmin(vals)) if vals.size else np.nan
    physical_ready = bool(meta["official"] and vals.size >= cfg.n_mass_min and mass_baseline >= cfg.mass_baseline_min_msun)
    summary = pd.DataFrame([dict(
        layer="Gaia_isochrone_mass_proxy", status="ok" if vals.size else "no_matches", isochrone_family=meta["family"], official_isochrone=bool(meta["official"]),
        N_matched=int(vals.size), mass_min_Msun=float(np.nanmin(vals)) if vals.size else np.nan,
        mass_max_Msun=float(np.nanmax(vals)) if vals.size else np.nan, mass_baseline_Msun=mass_baseline,
        median_cmd_distance=float(np.nanmedian(matched["iso_cmd_distance"])) if vals.size else np.nan,
        physical_mass_segregation_ready=physical_ready,
        rejection_reason="ready" if physical_ready else "not_official_or_mass_baseline_too_narrow_or_N_too_small"
    )])
    gaia2 = gaia.copy()
    gaia2 = gaia2.merge(matched[["source_id", "iso_mass_Msun", "iso_cmd_distance"]], on="source_id", how="left") if "source_id" in matched else gaia2
    return summary, gaia2



def load_hst_photometry(cfg: PipelineConfig, params: Dict[str, float]) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    p = discover_file(cfg.root, cfg.hst_photometry, [
        "*MGCS*FSR*1716*phot*.csv", "*FSR*1716*MGCS*phot*.csv", "*HST*FSR*1716*phot*.csv", "*FSR1716*HST*phot*.csv",
        "hst/*FSR*1716*.csv", "mgcs/*FSR*1716*.csv"
    ])
    if p is None:
        return None, dict(status="not_found_locally", path="")
    df = read_csv_optional(p, "hst_mgcs_photometry", required=False)
    if df is None:
        return None, dict(status="read_failed", path=str(p))
    df = normalize_column_names(df)

    f606 = first_present(df.columns, ["F606W", "f606w", "m_F606W", "mag_F606W", "F606W_mag", "VEGAMAG_F606W"])
    f814 = first_present(df.columns, ["F814W", "f814w", "m_F814W", "mag_F814W", "F814W_mag", "VEGAMAG_F814W"])
    ra = first_present(df.columns, ["ra", "RA", "ra_deg"])
    dec = first_present(df.columns, ["dec", "DEC", "dec_deg"])

    pix_x = first_present(df.columns, ["x", "X", "x_pix", "Xpix", "x_pixel"])
    pix_y = first_present(df.columns, ["y", "Y", "y_pix", "Ypix", "y_pixel"])

    x = pix_x
    y = pix_y
    radius_mode = "mgcs_pixel_frame"

    if pix_x is not None and pix_y is not None:
        df[pix_x] = pd.to_numeric(df[pix_x], errors="coerce")
        df[pix_y] = pd.to_numeric(df[pix_y], errors="coerce")
        df["R_deg"] = np.sqrt(
            (df[pix_x] - MGCS_XREF_PIX) ** 2 +
            (df[pix_y] - MGCS_YREF_PIX) ** 2
        ) * MGCS_SCALE_DEG_PIX
        df["R_pc"] = df["R_deg"] * DEG_TO_RAD * float(params["distance_kpc"]) * 1000.0
    else:
        x = first_present(df.columns, ["x_deg", "X_deg", "dx_deg", "xi_deg"])
        y = first_present(df.columns, ["y_deg", "Y_deg", "dy_deg", "eta_deg"])
        radius_mode = "tangent_plane_degrees"
        if x is None or y is None:
            if ra and dec and np.isfinite(float(params.get("ra0_deg", np.nan))) and np.isfinite(float(params.get("dec0_deg", np.nan))):
                ra0, dec0 = float(params["ra0_deg"]), float(params["dec0_deg"])
                df["x_deg"] = (pd.to_numeric(df[ra], errors="coerce") - ra0) * math.cos(math.radians(dec0))
                df["y_deg"] = (pd.to_numeric(df[dec], errors="coerce") - dec0)
                x, y = "x_deg", "y_deg"
        if x and y:
            df[x] = pd.to_numeric(df[x], errors="coerce")
            df[y] = pd.to_numeric(df[y], errors="coerce")
            df["R_deg"] = np.sqrt(df[x]**2 + df[y]**2)
            df["R_pc"] = df["R_deg"] * DEG_TO_RAD * float(params["distance_kpc"]) * 1000.0

    if f606 and f814:
        df[f606] = pd.to_numeric(df[f606], errors="coerce")
        df[f814] = pd.to_numeric(df[f814], errors="coerce")
        df["F606W_minus_F814W"] = df[f606] - df[f814]

    meta = dict(
        status="present", path=str(p), F606W_col=f606, F814W_col=f814,
        x_col=x, y_col=y, pixel_x_col=pix_x, pixel_y_col=pix_y,
        radius_mode=radius_mode, N=len(df)
    )
    return df, meta

def load_artificial_star_completeness(cfg: PipelineConfig) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    p = discover_file(cfg.root, cfg.hst_artificial_stars, [
        "*MGCS*FSR*1716*artificial*.csv", "*FSR*1716*AST*.csv", "*artificial*FSR*1716*.csv", "hst/*artificial*.csv", "mgcs/*artificial*.csv"
    ])
    if p is not None:
        df = read_csv_optional(p, "hst_mgcs_artificial_stars", required=False)
        if df is not None:
            df = normalize_column_names(df)
            return df, dict(status="present_ast_catalogue", path=str(p), physical=True, N=len(df))
    # Fallback supplied grid
    grid = read_csv_optional(cfg.resolve(cfg.completeness_grid), "completeness_grid", required=False)
    if grid is None:
        return None, dict(status="missing", physical=False)
    physical = bool("physical_flag" in grid.columns and pd.to_numeric(grid["physical_flag"], errors="coerce").fillna(0).max() >= 1)
    return grid, dict(status="present_grid", path=str(cfg.resolve(cfg.completeness_grid)), physical=physical, N=len(grid))


def completeness_from_ast(ast: pd.DataFrame, hst: pd.DataFrame, radius_col: str, mag_col: str, cfg: PipelineConfig) -> pd.DataFrame:
    """Build completeness grid from artificial-star catalogue if columns are recognized.

    Expected flexible columns include input/output magnitudes and recovered flag.
    """
    rec = first_present(ast.columns, ["recovered", "detected", "found", "is_recovered"])
    rcol = first_present(ast.columns, ["R_deg", "r_deg", "radius_deg", "R"])
    minput = first_present(ast.columns, ["F606W_in", "input_F606W", "mag_in", "m_in", "F606W_input", "F814W_in", "input_mag"])
    mout = first_present(ast.columns, ["F606W_out", "output_F606W", "mag_out", "m_out", "F606W_output", "F814W_out", "output_mag"])
    if rec is None and mout is not None:
        ast["__recovered"] = np.isfinite(pd.to_numeric(ast[mout], errors="coerce"))
        rec = "__recovered"
    if rcol is None or minput is None or rec is None:
        logging.warning("Artificial-star columns not recognized; cannot build physical completeness grid")
        return pd.DataFrame()
    ast[rcol] = pd.to_numeric(ast[rcol], errors="coerce")
    ast[minput] = pd.to_numeric(ast[minput], errors="coerce")
    recovered = ast[rec].astype(float) if ast[rec].dtype != bool else ast[rec].astype(int)
    r_edges = np.quantile(hst[radius_col].dropna(), np.linspace(0, 1, 5)) if radius_col in hst else np.linspace(0, np.nanmax(ast[rcol]), 5)
    m_edges = np.quantile(hst[mag_col].dropna(), np.linspace(0, 1, 9)) if mag_col in hst else np.linspace(np.nanmin(ast[minput]), np.nanmax(ast[minput]), 9)
    r_edges = np.unique(r_edges); m_edges = np.unique(m_edges)
    rows = []
    for i in range(len(r_edges)-1):
        for j in range(len(m_edges)-1):
            mask = (ast[rcol] >= r_edges[i]) & (ast[rcol] < r_edges[i+1]) & (ast[minput] >= m_edges[j]) & (ast[minput] < m_edges[j+1])
            n = int(mask.sum())
            c = float(np.nanmean(recovered[mask])) if n else np.nan
            rows.append(dict(r_min_deg=r_edges[i], r_max_deg=r_edges[i+1], mag_min=m_edges[j], mag_max=m_edges[j+1], C=c, n_ast=n, physical_flag=1,
                             method="HST_MGCS_artificial_star_tests", source="local_AST_catalogue"))
    return pd.DataFrame(rows)



def lookup_completeness(r: np.ndarray, mag: np.ndarray, grid: pd.DataFrame) -> np.ndarray:
    if grid is None or len(grid) == 0:
        return np.full_like(r, np.nan, dtype=float)
    g = normalize_column_names(grid)
    ccol = first_present(g.columns, ["C", "completeness", "recovery_fraction"])
    rmin = first_present(g.columns, ["r_min_deg", "R_min_deg", "radius_min_deg"])
    rmax = first_present(g.columns, ["r_max_deg", "R_max_deg", "radius_max_deg"])
    mmin = first_present(g.columns, ["mag_min", "g_min", "F606W_min", "m_min"])
    mmax = first_present(g.columns, ["mag_max", "g_max", "F606W_max", "m_max"])
    if not all([ccol, rmin, rmax, mmin, mmax]):
        return np.full_like(r, np.nan, dtype=float)

    rr = np.asarray(r, dtype=float)
    mmag = np.asarray(mag, dtype=float)
    out = np.full(len(rr), np.nan, dtype=float)

    for col in [ccol, rmin, rmax, mmin, mmax]:
        g[col] = pd.to_numeric(g[col], errors="coerce")

    for _, row in g.iterrows():
        if not np.isfinite(row[ccol]) or not np.isfinite(row[rmin]) or not np.isfinite(row[rmax]) or not np.isfinite(row[mmin]) or not np.isfinite(row[mmax]):
            continue
        mask = (rr >= row[rmin]) & (rr < row[rmax]) & (mmag >= row[mmin]) & (mmag < row[mmax])
        out[mask] = float(row[ccol])
    return out

def hst_mass_function_pipeline(cfg: PipelineConfig, params: Dict[str, float], layer_manifest: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    hst, hmeta = load_hst_photometry(cfg, params)
    ast, astmeta = load_artificial_star_completeness(cfg)

    official_path = discover_file(cfg.root, cfg.official_isochrone, [
        "*official*iso*.csv", "*PARSEC*FSR*1716*.csv", "*MIST*FSR*1716*.csv", "*BaSTI*FSR*1716*.csv", "isochrones/*.csv"
    ])
    iso, imeta = load_isochrone_any(official_path) if official_path else (None, dict(status="missing", official=False, family="missing"))

    gate = dict(
        layer="HST_MGCS_lowerMS_mass_function",
        hst_status=hmeta.get("status"), hst_path=hmeta.get("path", ""), N_hst=hmeta.get("N", 0),
        ast_status=astmeta.get("status"), ast_physical=bool(astmeta.get("physical", False)), ast_path=astmeta.get("path", ""),
        isochrone_status=imeta.get("status"), isochrone_family=imeta.get("family"), official_isochrone=bool(imeta.get("official", False)),
        physical_mass_function_ready=False,
        reason="not_evaluated"
    )

    if hst is None:
        gate["reason"] = "HST/MGCS photometry not found locally"
        return pd.DataFrame([gate]), None, pd.DataFrame()
    if iso is None or not imeta.get("official", False):
        gate["reason"] = "official PARSEC/MIST/BaSTI isochrone not found locally"
        return pd.DataFrame([gate]), hst, pd.DataFrame()
    if ast is None or not astmeta.get("physical", False):
        gate["reason"] = "physical artificial-star completeness not found; supplied grid may be Gaia-derived diagnostic only"
        return pd.DataFrame([gate]), hst, pd.DataFrame()

    hcols = hmeta
    if hcols.get("F606W_col") is None or hcols.get("F814W_col") is None or hcols.get("x_col") is None or hcols.get("y_col") is None:
        gate["reason"] = "HST columns F606W/F814W/position not recognized"
        return pd.DataFrame([gate]), hst, pd.DataFrame()
    icols = infer_iso_columns(iso, "hst")
    if not icols.get("mass") or not icols.get("F606W") or not icols.get("F814W"):
        gate["reason"] = "official isochrone HST F606W/F814W columns not recognized"
        return pd.DataFrame([gate]), hst, pd.DataFrame()

    D_pc = float(params["distance_kpc"]) * 1000.0
    DM = 5.0 * np.log10(D_pc / 10.0)
    ebv = float(params.get("ebv", np.nan))
    A606 = float(params.get("A_F606W", np.nan)) if "A_F606W" in params else np.nan
    A814 = float(params.get("A_F814W", np.nan)) if "A_F814W" in params else np.nan
    extinction_mode = "provided"
    if not np.isfinite(A606) and np.isfinite(ebv):
        A606 = cfg.A_F606W_over_EBV_default * ebv
        extinction_mode = "approximate_default_coefficients"
    if not np.isfinite(A814) and np.isfinite(ebv):
        A814 = cfg.A_F814W_over_EBV_default * ebv
        extinction_mode = "approximate_default_coefficients"
    f606, f814 = hcols["F606W_col"], hcols["F814W_col"]
    hst2 = hst.copy()
    hst2["F606W_abs"] = hst2[f606] - DM - A606
    hst2["F606W_minus_F814W_0"] = (hst2[f606] - hst2[f814]) - (A606 - A814)
    iso2 = iso.copy()
    iso2["__iso_color_606_814"] = pd.to_numeric(iso2[icols["F606W"]], errors="coerce") - pd.to_numeric(iso2[icols["F814W"]], errors="coerce")

    matched = match_isochrone_2d(hst2, iso2, "F606W_abs", "F606W_minus_F814W_0", icols["F606W"], "__iso_color_606_814", icols["mass"])
    vals = matched["iso_mass_Msun"].dropna().to_numpy(float)
    if vals.size == 0:
        gate["reason"] = "no valid HST-to-isochrone mass matches"
        return pd.DataFrame([gate]), matched, pd.DataFrame()

    # Build physical completeness grid if AST catalogue has raw artificial stars; otherwise use already supplied physical grid.
    grid = None
    if astmeta.get("status") == "present_ast_catalogue":
        grid = completeness_from_ast(ast, matched, "R_deg", f606, cfg)
    if grid is None or len(grid) == 0:
        grid = ast if astmeta.get("physical", False) else pd.DataFrame()
    # If the physical AST grid contains both F606W and F814W rows, use the F606W
    # completeness grid when mapping F606W selection magnitudes.
    grid_lookup = normalize_column_names(grid) if grid is not None and len(grid) else pd.DataFrame()
    filt_col = first_present(grid_lookup.columns, ["filter", "Filter"])
    if filt_col is not None:
        fmask = grid_lookup[filt_col].astype(str).str.upper().eq("F606W")
        if fmask.any():
            grid_lookup = grid_lookup.loc[fmask].copy()

    C = lookup_completeness(matched["R_deg"].to_numpy(float), matched[f606].to_numpy(float), grid_lookup)
    matched["completeness_C"] = C
    matched["weight_completeness"] = np.where(np.isfinite(C) & (C > 0), 1.0 / np.maximum(C, 0.05), np.nan)

    # Physical lower-MS valid-sample gate.
    # Evaluate after mass assignment and after AST completeness mapping.
    err606 = first_present(matched.columns, ["F606W_err", "e_F606W", "F606W_error", "sm_F606W"])
    err814 = first_present(matched.columns, ["F814W_err", "e_F814W", "F814W_error", "sm_F814W"])
    inst_col = first_present(matched.columns, ["Inst", "instrument"])

    if err606 is None:
        matched["__F606W_err_gate"] = np.nan
        err606 = "__F606W_err_gate"
    if err814 is None:
        matched["__F814W_err_gate"] = np.nan
        err814 = "__F814W_err_gate"

    phot_err_max = 0.30
    cmd_distance_max = 0.75

    inst_mask = pd.Series(True, index=matched.index)
    if inst_col is not None:
        # Current official isochrone is HST ACS/WFC; restrict physical MF gate to ACSWFC.
        inst_mask = matched[inst_col].astype(str).str.upper().str.contains("ACSWFC", na=False)

    valid_mask = (
        inst_mask &
        (pd.to_numeric(matched[f606], errors="coerce") > 0) &
        (pd.to_numeric(matched[f814], errors="coerce") > 0) &
        (pd.to_numeric(matched[err606], errors="coerce") > 0) &
        (pd.to_numeric(matched[err814], errors="coerce") > 0) &
        (pd.to_numeric(matched[err606], errors="coerce") < phot_err_max) &
        (pd.to_numeric(matched[err814], errors="coerce") < phot_err_max) &
        np.isfinite(pd.to_numeric(matched["iso_mass_Msun"], errors="coerce")) &
        np.isfinite(pd.to_numeric(matched["iso_cmd_distance"], errors="coerce")) &
        (pd.to_numeric(matched["iso_cmd_distance"], errors="coerce") <= cmd_distance_max) &
        np.isfinite(pd.to_numeric(matched["completeness_C"], errors="coerce")) &
        (pd.to_numeric(matched["completeness_C"], errors="coerce") >= cfg.completeness_min_for_physical)
    )

    good = matched.loc[valid_mask].copy()
    mass_span = float(np.nanmax(good["iso_mass_Msun"]) - np.nanmin(good["iso_mass_Msun"])) if len(good) else np.nan
    n_good = len(good)
    minC = float(np.nanmin(good["completeness_C"])) if len(good) else np.nan
    medC = float(np.nanmedian(good["completeness_C"])) if len(good) else np.nan

    # Inner/outer MF slopes.
    mf_rows = []
    if n_good >= cfg.n_mass_min and mass_span >= cfg.hst_lower_ms_min_span_msun:
        r50 = np.nanmedian(good["R_deg"])
        m_edges = np.linspace(np.nanmin(good["iso_mass_Msun"]), np.nanmax(good["iso_mass_Msun"]), 7)
        for region, mask in [("inner", good["R_deg"] <= r50), ("outer", good["R_deg"] > r50), ("all", np.isfinite(good["R_deg"]))]:
            sub = good.loc[mask].copy()
            mids, dens, counts, wsum = [], [], [], []
            for i in range(len(m_edges)-1):
                mm = (sub["iso_mass_Msun"] >= m_edges[i]) & (sub["iso_mass_Msun"] < m_edges[i+1])
                width = m_edges[i+1] - m_edges[i]
                ww = sub.loc[mm, "weight_completeness"].sum()
                mids.append(0.5*(m_edges[i]+m_edges[i+1]))
                dens.append(ww / width if width > 0 else np.nan)
                counts.append(int(mm.sum()))
                wsum.append(float(ww))
            mids = np.asarray(mids); dens = np.asarray(dens); counts = np.asarray(counts)
            fitmask = np.isfinite(mids) & np.isfinite(dens) & (dens > 0) & (counts >= 3)
            alpha, intercept = np.nan, np.nan
            if fitmask.sum() >= 3:
                # dN/dm ∝ m^alpha
                alpha, intercept = np.polyfit(np.log10(mids[fitmask]), np.log10(dens[fitmask]), 1)
            mf_rows.append(dict(region=region, N=len(sub), mass_min=float(np.nanmin(sub["iso_mass_Msun"])) if len(sub) else np.nan,
                                mass_max=float(np.nanmax(sub["iso_mass_Msun"])) if len(sub) else np.nan,
                                completeness_min=float(np.nanmin(sub["completeness_C"])) if len(sub) else np.nan,
                                alpha_MF=alpha, intercept=intercept))
    mf = pd.DataFrame(mf_rows)
    ready = bool(
        n_good >= cfg.n_mass_min and mass_span >= cfg.hst_lower_ms_min_span_msun and
        minC >= cfg.completeness_min_for_physical and imeta.get("official", False) and astmeta.get("physical", False) and len(mf) >= 3
    )
    gate.update(dict(
        N_hst_mass=n_good, mass_min_Msun=float(np.nanmin(good["iso_mass_Msun"])) if len(good) else np.nan,
        mass_max_Msun=float(np.nanmax(good["iso_mass_Msun"])) if len(good) else np.nan,
        mass_baseline_Msun=mass_span, completeness_min=minC, completeness_median=medC,
        extinction_mode=extinction_mode,
        cmd_distance_threshold=cmd_distance_max,
        phot_err_threshold=phot_err_max,
        radius_mode=hmeta.get("radius_mode", ""),
        physical_mass_function_ready=ready,
        reason="ready: HST lower-MS + official isochrone + artificial-star completeness" if ready else "failed gate: N/mass_span/completeness/official_isochrone/AST insufficient"
    ))
    return pd.DataFrame([gate]), matched, mf


# -----------------------------------------------------------------------------
# Claim registry and novelty strengthening
# -----------------------------------------------------------------------------

def build_claim_registry(struct: pd.DataFrame, rot: pd.DataFrame, lum: pd.DataFrame, gaia_iso: pd.DataFrame,
                         hst_gate: pd.DataFrame, layer_manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = struct.iloc[0].to_dict() if len(struct) else {}
    r = rot.iloc[0].to_dict() if len(rot) else {}
    l = lum.iloc[0].to_dict() if len(lum) else {}
    gi = gaia_iso.iloc[0].to_dict() if len(gaia_iso) else {}
    hg = hst_gate.iloc[0].to_dict() if len(hst_gate) else {}

    rows.append(dict(
        claim="Gaia DR3 structural constraints for FSR 1716",
        status="allowed",
        evidence=f"N_primary={s.get('N_primary', np.nan)}, R50={s.get('R50_deg', np.nan):.5g} deg, R90={s.get('R90_deg', np.nan):.5g} deg",
        manuscript_action="Present as robust Gaia-selected structural proxy; avoid full King-model overclaim unless fitted."
    ))
    rot_allowed = r.get("rotation_flag") == "robust_rotation_candidate"
    rows.append(dict(
        claim="Internal rotation detection",
        status="allowed_as_candidate_only" if not rot_allowed else "allowed_if_control_fields_confirm",
        evidence=f"Vrot_peak={r.get('Vrot_peak_masyr', np.nan):.5g} mas/yr; sign_p={r.get('sign_flip_p', np.nan):.4g}; angle_p={r.get('angle_scramble_p', np.nan):.4g}; ΔBIC(M1-M0)={r.get('deltaBIC_M1_vs_M0', np.nan):.4g}",
        manuscript_action="Use 'weak tangential proper-motion asymmetry' unless null tests, BIC, and offset fields jointly pass."
    ))
    rows.append(dict(
        claim="Gaia-band luminosity segregation",
        status="not_detected" if l.get("interpretation") == "not_significant" else "candidate",
        evidence=f"Sseg={l.get('Sseg_log_R50_faint_over_bright', np.nan):.5g}, p={l.get('p_perm', np.nan):.4g}",
        manuscript_action="Report as Gaia-band luminosity result, not physical mass segregation."
    ))
    gaia_mass_ready = bool(gi.get("physical_mass_segregation_ready", False))
    rows.append(dict(
        claim="Physical mass segregation from Gaia alone",
        status="blocked" if not gaia_mass_ready else "allowed",
        evidence=f"official_isochrone={gi.get('official_isochrone')}; N={gi.get('N_matched')}; Δm={gi.get('mass_baseline_Msun')} Msun",
        manuscript_action="Do not claim Gaia-only physical mass segregation unless mass baseline and completeness gates pass."
    ))
    hst_ready = bool(hg.get("physical_mass_function_ready", False))
    rows.append(dict(
        claim="Physical mass segregation / radial mass-function gradient from HST lower MS",
        status="allowed_for_completeness_corrected_lowerMS_mass_function_test" if hst_ready else "blocked_after_valid_sample_filtering",
        evidence=f"HST={hg.get('hst_status')}; AST={hg.get('ast_status')}; official_iso={hg.get('official_isochrone')}; N={hg.get('N_hst_mass')}; Δm={hg.get('mass_baseline_Msun')}; Cmin={hg.get('completeness_min')}",
        manuscript_action="Present as a completeness-corrected HST lower-main-sequence mass-function test if allowed. Do not call it a mass-segregation detection unless radial-slope significance tests pass."
    ))
    pm_present = (layer_manifest.query("layer == 'Gaia+HST absolute PM catalogue'")["status"].iloc[0] == "present") if "Gaia+HST absolute PM catalogue" in layer_manifest["layer"].values else False
    rows.append(dict(
        claim="Improved systemic proper motion from Gaia+HST/MGCS",
        status="allowed_if_catalogue_ingested" if pm_present else "metadata_context_only_until_catalogue_ingested",
        evidence=f"Gaia+HST PM local layer present={pm_present}",
        manuscript_action="Use MGCS absolute PM as an external validation layer; quote Gaia-only and Gaia+HST values separately."
    ))
    return pd.DataFrame(rows)


def write_manuscript_numbers(out: Path, struct: pd.DataFrame, rot: pd.DataFrame, lum: pd.DataFrame, gaia_iso: pd.DataFrame, hst_gate: pd.DataFrame) -> None:
    s = struct.iloc[0].to_dict() if len(struct) else {}
    r = rot.iloc[0].to_dict() if len(rot) else {}
    l = lum.iloc[0].to_dict() if len(lum) else {}
    gi = gaia_iso.iloc[0].to_dict() if len(gaia_iso) else {}
    hg = hst_gate.iloc[0].to_dict() if len(hst_gate) else {}
    lines = []
    lines.append("FSR 1716 claim-gated key numbers for manuscript revision")
    lines.append("=========================================================")
    lines.append(f"Primary Gaia members: N_primary = {s.get('N_primary', np.nan)}; kinematic sample N_kin = {s.get('N_kin', np.nan)}")
    lines.append(f"Systemic Gaia PM: mu_alpha* = {s.get('mu0_ra_masyr', np.nan):.5f} mas/yr, mu_delta = {s.get('mu0_dec_masyr', np.nan):.5f} mas/yr")
    lines.append(f"Radial scales: R50 = {s.get('R50_deg', np.nan):.5f} deg = {s.get('R50_pc', np.nan):.2f} pc; R90 = {s.get('R90_deg', np.nan):.5f} deg = {s.get('R90_pc', np.nan):.2f} pc")
    lines.append(f"Ellipticity proxy: e = {s.get('ellipticity', np.nan):.3f}; PA = {s.get('PA_deg', np.nan):.2f} deg")
    lines.append(f"Outer candidates: N = {s.get('outer_candidates_beyond_R90', np.nan)}, Rayleigh p = {s.get('Rayleigh_p', np.nan):.4f}")
    lines.append(f"Tangential PM asymmetry: V_peak = {r.get('Vrot_peak_masyr', np.nan):.5f} mas/yr = {r.get('Vrot_peak_kms', np.nan):.2f} km/s; sign p = {r.get('sign_flip_p', np.nan):.4f}; angle p = {r.get('angle_scramble_p', np.nan):.4f}; flag = {r.get('rotation_flag')}")
    lines.append(f"Gaia luminosity segregation: Sseg = {l.get('Sseg_log_R50_faint_over_bright', np.nan):.5f}; p = {l.get('p_perm', np.nan):.4f}; interpretation = {l.get('interpretation')}")
    lines.append(f"Gaia isochrone mass proxy: official = {gi.get('official_isochrone')}; N = {gi.get('N_matched')}; Δm = {gi.get('mass_baseline_Msun')} Msun; ready = {gi.get('physical_mass_segregation_ready')}")
    lines.append(f"HST/MGCS lower-MS mass function gate: HST = {hg.get('hst_status')}; AST = {hg.get('ast_status')}; official_iso = {hg.get('official_isochrone')}; ready = {hg.get('physical_mass_function_ready')}; reason = {hg.get('reason')}")
    lines.append("")
    lines.append("Recommended novelty framing:")
    lines.append("  The paper should not be framed as a Gaia-only rotation or mass-segregation discovery. Its stronger version is a claim-gated Gaia+HST/MGCS analysis: Gaia provides structural and kinematic constraints, while HST/MGCS lower-main-sequence photometry plus artificial-star completeness enables the first physically gated mass-function/segregation test for this data-limited low-latitude cluster, if the HST/AST/official-isochrone layers are actually ingested.")
    (out / "manuscript_key_numbers_and_novelty.txt").write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def make_plots(cfg: PipelineConfig, gaia: pd.DataFrame, kin: pd.DataFrame, rot_prof: pd.DataFrame, disp: pd.DataFrame,
               hst_matched: Optional[pd.DataFrame] = None, mf: Optional[pd.DataFrame] = None) -> None:
    if plt is None:
        logging.warning("matplotlib unavailable; skipping plots")
        return
    figdir = cfg.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    prim = gaia[gaia["primary"]]
    plt.figure(figsize=(6, 5))
    plt.scatter(gaia["x_deg"], gaia["y_deg"], s=2, alpha=0.15, label="all Gaia")
    plt.scatter(prim["x_deg"], prim["y_deg"], s=12, alpha=0.8, label="primary")
    plt.xlabel("x [deg]"); plt.ylabel("y [deg]"); plt.legend(); plt.title("FSR 1716 Gaia membership")
    plt.tight_layout(); plt.savefig(figdir / "FSR1716_gaia_membership.png", dpi=200); plt.close()

    plt.figure(figsize=(6, 5))
    plt.scatter(gaia["BP_RP_0"], gaia["G_abs"], s=2, alpha=0.08, label="all Gaia")
    plt.scatter(prim["BP_RP_0"], prim["G_abs"], s=12, alpha=0.8, label="primary")
    plt.gca().invert_yaxis(); plt.xlabel("(BP-RP)0"); plt.ylabel("MG"); plt.legend(); plt.title("Gaia CMD")
    plt.tight_layout(); plt.savefig(figdir / "FSR1716_gaia_CMD.png", dpi=200); plt.close()

    if len(rot_prof):
        plt.figure(figsize=(6, 4))
        yerr = np.vstack([rot_prof["muT_med_masyr"] - rot_prof["muT_ci025"], rot_prof["muT_ci975"] - rot_prof["muT_med_masyr"]])
        plt.errorbar(rot_prof["Rmid_deg"], rot_prof["muT_med_masyr"], yerr=yerr, fmt="o")
        plt.axhline(0, lw=1)
        plt.xlabel("R [deg]"); plt.ylabel("median mu_T [mas/yr]"); plt.title("Tangential proper-motion profile")
        plt.tight_layout(); plt.savefig(figdir / "FSR1716_rotation_profile.png", dpi=200); plt.close()

    if len(disp):
        plt.figure(figsize=(6, 4))
        plt.plot(disp["Rmid_deg"], disp["sigmaR_int_masyr"], marker="o", label="radial")
        plt.plot(disp["Rmid_deg"], disp["sigmaT_int_masyr"], marker="s", label="tangential")
        plt.xlabel("R [deg]"); plt.ylabel("intrinsic sigma [mas/yr]"); plt.legend(); plt.title("PM dispersion profile")
        plt.tight_layout(); plt.savefig(figdir / "FSR1716_PM_dispersion.png", dpi=200); plt.close()

    if hst_matched is not None and len(hst_matched) and "iso_mass_Msun" in hst_matched.columns:
        f606 = first_present(hst_matched.columns, ["F606W", "f606w", "m_F606W", "mag_F606W", "F606W_mag", "VEGAMAG_F606W"])
        f814 = first_present(hst_matched.columns, ["F814W", "f814w", "m_F814W", "mag_F814W", "F814W_mag", "VEGAMAG_F814W"])
        if f606 and f814:
            plt.figure(figsize=(6, 5))
            plt.scatter(hst_matched[f606] - hst_matched[f814], hst_matched[f606], s=5, alpha=0.6)
            plt.gca().invert_yaxis(); plt.xlabel("F606W-F814W"); plt.ylabel("F606W"); plt.title("HST/MGCS CMD")
            plt.tight_layout(); plt.savefig(figdir / "FSR1716_HST_CMD.png", dpi=200); plt.close()

    if mf is not None and len(mf):
        plt.figure(figsize=(6, 4))
        plt.bar(mf["region"], mf["alpha_MF"])
        plt.axhline(0, lw=1)
        plt.ylabel("mass-function slope alpha")
        plt.title("Completeness-corrected MF slopes")
        plt.tight_layout(); plt.savefig(figdir / "FSR1716_HST_MF_slopes.png", dpi=200); plt.close()


# -----------------------------------------------------------------------------
# Main pipeline
# -----------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig) -> Dict[str, Any]:
    setup_logging(cfg.out)
    logging.info("Starting FSR1716 MGCS claim-gated pipeline")
    logging.info("Root: %s", cfg.root)
    logging.info("Output: %s", cfg.out)

    params = load_cluster_params(cfg)
    if cfg.download_gaia_quality:
        fetch_gaia_dr3_quality(cfg, params)
    if cfg.download_mast:
        query_mgcs_hst_observations(cfg, params)

    layer_manifest = build_layer_manifest(cfg, params)
    write_table(layer_manifest, cfg.out / "external_data_layer_manifest.csv")

    gaia = load_and_prepare_gaia(cfg, params)
    gaia = merge_gaia_quality_if_available(cfg, gaia)
    kin0 = select_primary_kinematic(gaia, cfg)
    mu0 = (kin0.attrs["mu0_ra"], kin0.attrs["mu0_dec"])
    kin = add_pm_components(kin0, params, mu0)
    kin.attrs["mu0_ra"] = mu0[0]
    kin.attrs["mu0_dec"] = mu0[1]

    struct, density = structural_diagnostics(gaia, kin, params)
    disp = pm_dispersion_profile(kin, params, cfg.n_radial_bins)
    rot, rot_prof, rot_models = rotation_diagnostics(kin, params, cfg)
    lum = luminosity_segregation(gaia, cfg)
    gaia_iso, gaia_with_mass = gaia_isochrone_diagnostics(gaia, cfg)
    hst_gate, hst_matched, mf = hst_mass_function_pipeline(cfg, params, layer_manifest)
    claim_registry = build_claim_registry(struct, rot, lum, gaia_iso, hst_gate, layer_manifest)

    # Write outputs
    write_table(struct, cfg.out / "01_gaia_structural_summary.csv")
    write_table(density, cfg.out / "02_gaia_density_profile.csv")
    write_table(kin, cfg.out / "03_gaia_primary_kinematics_with_pm_components.csv")
    write_table(disp, cfg.out / "04_gaia_pm_dispersion_profile.csv")
    write_table(rot, cfg.out / "05_gaia_rotation_summary.csv")
    write_table(rot_prof, cfg.out / "06_gaia_rotation_profile.csv")
    write_table(rot_models, cfg.out / "07_gaia_rotation_model_comparison.csv")
    write_table(lum, cfg.out / "08_gaia_luminosity_segregation.csv")
    write_table(gaia_iso, cfg.out / "09_gaia_isochrone_mass_gate.csv")
    write_table(hst_gate, cfg.out / "10_hst_mgcs_mass_function_gate.csv")
    if hst_matched is not None:
        write_table(hst_matched, cfg.out / "11_hst_mgcs_photometry_with_masses.csv")
    if mf is not None and len(mf):
        write_table(mf, cfg.out / "12_hst_mgcs_mass_function_slopes.csv")
    write_table(claim_registry, cfg.out / "13_claim_registry_for_manuscript.csv")
    write_manuscript_numbers(cfg.out, struct, rot, lum, gaia_iso, hst_gate)

    # Machine-readable run manifest
    run_manifest = {
        "pipeline": "run_fsr1716_claim_gated_analysis.py",
        "seed": cfg.seed,
        "root": str(cfg.root),
        "out": str(cfg.out),
        "selection": {"Pmem_min": cfg.pmin_primary, "qflag_min": cfg.qmin_primary, "pm_clip_sigma": cfg.pm_clip_sigma},
        "claim_gates": {
            "mass_baseline_min_msun": cfg.mass_baseline_min_msun,
            "n_mass_min": cfg.n_mass_min,
            "n_mass_bin_min": cfg.n_mass_bin_min,
            "completeness_min_for_physical": cfg.completeness_min_for_physical,
        },
        "outputs": sorted([p.name for p in cfg.out.glob("*.csv")])
    }
    (cfg.out / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    if cfg.make_plots:
        make_plots(cfg, gaia_with_mass, kin, rot_prof, disp, hst_matched, mf)

    logging.info("Pipeline finished")
    return dict(
        params=params, layer_manifest=layer_manifest, structural=struct, density=density, kinematics=kin,
        dispersion=disp, rotation=rot, rotation_profile=rot_prof, rotation_models=rot_models,
        luminosity=lum, gaia_iso=gaia_iso, hst_gate=hst_gate, mf=mf, claims=claim_registry
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> PipelineConfig:
    ap = argparse.ArgumentParser(description="FSR1716 Gaia--HST/MGCS claim-gated pipeline")
    ap.add_argument("--root", default=".", help="Project root containing FSR_1716*.csv files")
    ap.add_argument("--out", default="outputs_FSR1716_claim_gated_mgcs", help="Output directory")
    ap.add_argument("--official-isochrone", default=None, help="Official PARSEC/MIST/BaSTI isochrone CSV/table")
    ap.add_argument("--hst-photometry", default=None, help="HST/MGCS photometry CSV")
    ap.add_argument("--hst-artificial-stars", default=None, help="HST/MGCS artificial-star test CSV or physical completeness grid")
    ap.add_argument("--hst-gaia-pm", default=None, help="HST+Gaia absolute proper-motion catalogue CSV")
    ap.add_argument("--control-fields", default=None, help="Real offset/control-field catalogue CSV")
    ap.add_argument("--pmin", type=float, default=0.90, help="Primary membership probability threshold")
    ap.add_argument("--qmin", type=int, default=2, help="Primary qflag threshold")
    ap.add_argument("--nboot", type=int, default=2000, help="Bootstrap/null iterations")
    ap.add_argument("--make-plots", action="store_true", help="Write diagnostic PNG figures")
    ap.add_argument("--download-mast", action="store_true", help="Query MAST for HST/MGCS observation metadata; requires astroquery+astropy+internet")
    ap.add_argument("--download-gaia-quality", action="store_true", help="Query Gaia DR3 optional quality columns; requires astroquery+internet")
    args = ap.parse_args(argv)

    return PipelineConfig(
        root=Path(args.root).resolve(),
        out=Path(args.out).resolve(),
        official_isochrone=Path(args.official_isochrone) if args.official_isochrone else None,
        hst_photometry=Path(args.hst_photometry) if args.hst_photometry else None,
        hst_artificial_stars=Path(args.hst_artificial_stars) if args.hst_artificial_stars else None,
        hst_gaia_pm=Path(args.hst_gaia_pm) if args.hst_gaia_pm else None,
        control_fields=Path(args.control_fields) if args.control_fields else None,
        pmin_primary=args.pmin,
        qmin_primary=args.qmin,
        n_bootstrap=args.nboot,
        make_plots=args.make_plots,
        download_mast=args.download_mast,
        download_gaia_quality=args.download_gaia_quality,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    try:
        run_pipeline(cfg)
        return 0
    except Exception as exc:
        logging.exception("Pipeline failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
