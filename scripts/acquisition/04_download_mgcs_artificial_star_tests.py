# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 17:20:47 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import sys
import site
import time
import numpy as np
import pandas as pd

USER_SITE = site.getusersitepackages()
if USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)

import pyvo

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "mgcs_ast"
OUT.mkdir(exist_ok=True)

TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"
svc = pyvo.dal.TAPService(TAP_URL)

TARGET = "FSR-1716"

TABLE_ASTROINFO = '"J/A+A/709/A140/astroinf"'
TABLE_ASTRO_IO  = '"J/A+A/709/A140/astro-io"'
TABLE_PHOT_IO   = '"J/A+A/709/A140/phot-io"'

ASTROINFO_OUT = OUT / "FSR1716_MGCS_AST_astroinf.csv"
ASTROIO_OUT   = OUT / "FSR1716_MGCS_AST_astro_io.csv"
PHOTIO_OUT    = OUT / "FSR1716_MGCS_AST_phot_io.csv"
JOINED_OUT    = OUT / "FSR1716_MGCS_AST_joined_F606W_F814W.csv"
GRID_OUT      = OUT / "FSR1716_MGCS_AST_physical_completeness.csv"

MAX_RETRIES = 5
WAIT_SECONDS = 40


def run_tap(adql, maxrec=3000000):
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"\nAttempt {attempt}/{MAX_RETRIES}")
        print("ADQL preview:")
        print(adql[:1000])

        try:
            result = svc.search(adql, maxrec=maxrec)
            return result.to_table().to_pandas()

        except Exception as e:
            print("Sync failed:", type(e).__name__, str(e)[:400])

            try:
                print("Trying async TAP...")
                job = svc.submit_job(adql, maxrec=maxrec)
                job.run()
                job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=1800)

                print("Async phase:", job.phase)

                if job.phase == "COMPLETED":
                    result = job.fetch_result()
                    return result.to_table().to_pandas()

            except Exception as e2:
                print("Async failed:", type(e2).__name__, str(e2)[:400])

        if attempt < MAX_RETRIES:
            print(f"Waiting {WAIT_SECONDS} seconds...")
            time.sleep(WAIT_SECONDS)

    raise RuntimeError("TAP query failed after all retries.")


def save(df, path):
    df.to_csv(path, index=False)
    print("Saved:", path)
    print("shape:", df.shape)
    print("columns:", list(df.columns))


def download_astroinfo():
    adql = f"""
    SELECT *
    FROM {TABLE_ASTROINFO}
    WHERE "Cluster" = '{TARGET}'
    """
    df = run_tap(adql, maxrec=100)
    save(df, ASTROINFO_OUT)
    return df


def download_astro_io():
    adql = f"""
    SELECT *
    FROM {TABLE_ASTRO_IO}
    WHERE "Cluster" = '{TARGET}'
    """
    df = run_tap(adql, maxrec=3000000)
    save(df, ASTROIO_OUT)
    return df


def download_phot_io():
    # FSR-1716 uchun faqat lower-MS uchun kerakli F606W/F814W filterlarni olamiz.
    adql = f"""
    SELECT *
    FROM {TABLE_PHOT_IO}
    WHERE "Cluster" = '{TARGET}'
    AND "Filter" IN ('F606W', 'F814W')
    """
    df = run_tap(adql, maxrec=6000000)
    save(df, PHOTIO_OUT)
    return df


def make_ast_completeness_grid(astroinf, astroio, photio):
    # Ustun nomlarini tekislash
    astroinf = astroinf.copy()
    astroio = astroio.copy()
    photio = photio.copy()

    print("\nAST photio filter counts:")
    print(photio["Filter"].astype(str).value_counts())

    print("\nAST photio instrument counts:")
    print(photio["Inst"].astype(str).value_counts())

    # FSR-1716 astroinf: Xref/Yref/Scale
    # VizieR nomlari ba'zan RAJ2000/DEJ2000 yoki RAdeg/DEdeg bo'lishi mumkin.
    xref_col = "Xref" if "Xref" in astroinf.columns else None
    yref_col = "Yref" if "Yref" in astroinf.columns else None
    scale_col = "Scale" if "Scale" in astroinf.columns else None

    if xref_col is None or yref_col is None or scale_col is None:
        print("astroinf columns:", list(astroinf.columns))
        raise RuntimeError("Xref/Yref/Scale topilmadi.")

    Xref = float(astroinf.iloc[0][xref_col])
    Yref = float(astroinf.iloc[0][yref_col])
    scale_mas_pix = float(astroinf.iloc[0][scale_col])
    scale_deg_pix = scale_mas_pix / 1000.0 / 3600.0

    print("\nReference:")
    print("Xref =", Xref)
    print("Yref =", Yref)
    print("Scale mas/pix =", scale_mas_pix)
    print("Scale deg/pix =", scale_deg_pix)

    # astro-io: xi, yi artificial-star input positions
    # VizieR ustunlari odatda RAi, DEi, xi, yi, RAo, DEo, xo, yo, Id
    need = ["Cluster", "Id", "xi", "yi"]
    missing = [c for c in need if c not in astroio.columns]
    if missing:
        print("astroio columns:", list(astroio.columns))
        raise RuntimeError(f"astroio missing columns: {missing}")

    pos = astroio[["Cluster", "Id", "xi", "yi"]].copy()
    pos["R_deg"] = np.sqrt((pos["xi"] - Xref)**2 + (pos["yi"] - Yref)**2) * scale_deg_pix

    # phot-io: mi input mag, mo output mag, fo/go output exposure counts
    need = ["Cluster", "Id", "Inst", "Filter", "mi", "mo", "fo", "go"]
    missing = [c for c in need if c not in photio.columns]
    if missing:
        print("photio columns:", list(photio.columns))
        raise RuntimeError(f"photio missing columns: {missing}")

    ph = photio[["Cluster", "Id", "Inst", "Filter", "mi", "mo", "fo", "go", "smo", "qo", "oo", "rxso"]].copy()

    # Recovered criterion:
    # phot-io ReadMe: all output values are set to 0 if star is not measured.
    # Shuning uchun mo>0, fo>0, go>0 bo'lsa recovered.
    ph["recovered"] = (
        ph["mo"].notna()
        & (ph["mo"] > 0)
        & (ph["fo"].fillna(0) > 0)
        & (ph["go"].fillna(0) > 0)
    ).astype(int)

    # Photometric sanity flag: juda katta input-output farqlarni alohida belgilaymiz.
    ph["dm"] = ph["mo"] - ph["mi"]
    ph["recovered_good"] = (
        (ph["recovered"] == 1)
        & np.isfinite(ph["dm"])
        & (ph["dm"].abs() < 0.75)
    ).astype(int)

    joined = pd.merge(ph, pos, on=["Cluster", "Id"], how="left")
    joined.to_csv(JOINED_OUT, index=False)

    print("\nJoined AST saved:", JOINED_OUT)
    print("Joined shape:", joined.shape)

    # Asosiy completeness grid: radius + input magnitude bin.
    # HST lower-MS uchun F606W va F814W alohida completeness.
    grids = []

    # Radius bins: data quantile asosida emas, fizik radial binlar.
    # MGCS FSR-1716 field ichidagi R_deg bo'yicha 6 bin.
    rmax = np.nanpercentile(joined["R_deg"], 99.5)
    r_edges = np.linspace(0, rmax, 7)

    for filt in ["F606W", "F814W"]:
        sub = joined[joined["Filter"].astype(str) == filt].copy()
        if len(sub) == 0:
            continue

        # magnitude bins: 0.5 mag
        mmin = np.floor(np.nanpercentile(sub["mi"], 1) * 2) / 2
        mmax = np.ceil(np.nanpercentile(sub["mi"], 99) * 2) / 2
        m_edges = np.arange(mmin, mmax + 0.5001, 0.5)

        for i in range(len(r_edges) - 1):
            r0, r1 = r_edges[i], r_edges[i + 1]

            for j in range(len(m_edges) - 1):
                m0, m1 = m_edges[j], m_edges[j + 1]

                q = sub[
                    (sub["R_deg"] >= r0)
                    & (sub["R_deg"] < r1)
                    & (sub["mi"] >= m0)
                    & (sub["mi"] < m1)
                ]

                n_inj = len(q)
                if n_inj == 0:
                    continue

                n_rec = int(q["recovered"].sum())
                n_good = int(q["recovered_good"].sum())

                grids.append({
                    "cluster": TARGET,
                    "filter": filt,
                    "r_min_deg": r0,
                    "r_max_deg": r1,
                    "mag_min": m0,
                    "mag_max": m1,
                    "C": n_rec / n_inj,
                    "C_good": n_good / n_inj,
                    "n_injected": n_inj,
                    "n_recovered": n_rec,
                    "n_recovered_good": n_good,
                    "physical_flag": 1,
                    "method": "MGCS_HST_artificial_star_injection_recovery",
                    "source": "CDS J/A+A/709/A140 astro-io.dat + phot-io.dat",
                    "notes": "C uses mo>0 and fo/go>0; C_good also requires |mo-mi|<0.75 mag"
                })

    grid = pd.DataFrame(grids)
    grid.to_csv(GRID_OUT, index=False)

    print("\nPhysical AST completeness grid saved:")
    print(GRID_OUT)
    print("Grid shape:", grid.shape)

    print("\nGrid head:")
    print(grid.head(20).to_string(index=False))

    print("\nCompleteness summary:")
    print(grid.groupby("filter")[["C", "C_good", "n_injected"]].agg(["count", "median", "min", "max"]).to_string())

    return joined, grid


def main():
    if ASTROINFO_OUT.exists():
        astroinf = pd.read_csv(ASTROINFO_OUT)
        print("Loaded existing:", ASTROINFO_OUT)
    else:
        astroinf = download_astroinfo()

    if ASTROIO_OUT.exists():
        astroio = pd.read_csv(ASTROIO_OUT)
        print("Loaded existing:", ASTROIO_OUT, astroio.shape)
    else:
        astroio = download_astro_io()

    if PHOTIO_OUT.exists():
        photio = pd.read_csv(PHOTIO_OUT)
        print("Loaded existing:", PHOTIO_OUT, photio.shape)
    else:
        photio = download_phot_io()

    make_ast_completeness_grid(astroinf, astroio, photio)

    print("\nDONE.")
    print("Use this physical AST grid in the pipeline:")
    print(r"mgcs_ast/FSR1716_MGCS_AST_physical_completeness.csv")


if __name__ == "__main__":
    main()