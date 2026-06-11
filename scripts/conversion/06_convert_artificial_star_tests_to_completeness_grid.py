# -*- coding: utf-8 -*-
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")

ZIP_PATH = ROOT / "FSR-1716.zip"
OUT_DIR = ROOT / "mgcs_ast"
OUT_DIR.mkdir(exist_ok=True)

ASTRO_IO_NAME = "FSR-1716/ARTIFICIAL/FSR-1716.ASTRO.IO"
PHOT_IO_FILES = {
    "F606W": "FSR-1716/ARTIFICIAL/FSR-1716.ACSWFC.F606W.PHOT.IO",
    "F814W": "FSR-1716/ARTIFICIAL/FSR-1716.ACSWFC.F814W.PHOT.IO",
}

JOINED_OUT = OUT_DIR / "FSR1716_MGCS_AST_joined_ACSWFC_F606W_F814W.csv"
GRID_OUT = OUT_DIR / "FSR1716_MGCS_AST_physical_completeness.csv"


def read_comment_header_from_zip(z, name):
    lines = []
    with z.open(name) as f:
        for raw in f:
            s = raw.decode("utf-8", errors="ignore").rstrip()
            if s.startswith("#"):
                lines.append(s)
            else:
                break
    return lines


def read_astro_io(z):
    cols = ["rai", "deci", "xi", "yi", "rao", "deco", "xo", "yo", "id"]

    with z.open(ASTRO_IO_NAME) as f:
        df = pd.read_csv(
            f,
            sep=r"\s+",
            comment="#",
            names=cols,
            engine="python"
        )

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def read_phot_io(z, filt, name):
    cols = ["mi", "mo", "smo", "qo", "oo", "fo", "go", "rxso", "skyo", "rmsskyo", "id"]

    with z.open(name) as f:
        df = pd.read_csv(
            f,
            sep=r"\s+",
            comment="#",
            names=cols,
            engine="python"
        )

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["filter"] = filt
    df["instrument"] = "ACSWFC"

    return df


def main():
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"ZIP topilmadi: {ZIP_PATH}")

    print("Reading:", ZIP_PATH)

    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        print("\nZIP ichidagi asosiy fayllar:")
        for n in z.namelist():
            if "ARTIFICIAL" in n or n.endswith(".PHOT") or n.endswith(".ASTRO"):
                print(n)

        header = read_comment_header_from_zip(z, ASTRO_IO_NAME)
        print("\nASTRO.IO header:")
        for h in header[:15]:
            print(h)

        astro = read_astro_io(z)
        print("\nASTRO.IO shape:", astro.shape)
        print(astro.head().to_string(index=False))

        phot_frames = []
        for filt, fname in PHOT_IO_FILES.items():
            ph = read_phot_io(z, filt, fname)
            phot_frames.append(ph)
            print(f"\n{filt} PHOT.IO shape:", ph.shape)
            print(ph.head().to_string(index=False))

    phot = pd.concat(phot_frames, ignore_index=True)

    # Header’dan ma’lum: Xref=5000, Yref=5000, scale=40 mas/pix.
    XREF = 5000.0
    YREF = 5000.0
    SCALE_MAS_PIX = 40.0
    SCALE_DEG_PIX = SCALE_MAS_PIX / 1000.0 / 3600.0

    astro["R_deg"] = np.sqrt((astro["xi"] - XREF)**2 + (astro["yi"] - YREF)**2) * SCALE_DEG_PIX

    # Input/output AST join
    joined = pd.merge(
        phot,
        astro[["id", "xi", "yi", "xo", "yo", "R_deg"]],
        on="id",
        how="left"
    )

    # MGCS PHOT.IO formatida mo=0, fo=0, go=0 bo‘lsa star recover qilinmagan.
    joined["recovered"] = (
        joined["mo"].notna()
        & (joined["mo"] > 0)
        & (joined["fo"].fillna(0) > 0)
        & (joined["go"].fillna(0) > 0)
    ).astype(int)

    joined["dm"] = joined["mo"] - joined["mi"]

    # Qattiqroq sifat mezoni: recover bo‘lgan va input-output farqi katta emas.
    joined["recovered_good"] = (
        (joined["recovered"] == 1)
        & np.isfinite(joined["dm"])
        & (joined["dm"].abs() < 0.75)
    ).astype(int)

    joined["cluster"] = "FSR-1716"
    joined["method"] = "MGCS_HST_artificial_star_injection_recovery"
    joined["source"] = "FSR-1716.zip ARTIFICIAL/ASTRO.IO + ACSWFC PHOT.IO"
    joined["physical_flag"] = 1

    joined.to_csv(JOINED_OUT, index=False)
    print("\nJoined AST saved:", JOINED_OUT)
    print("Joined shape:", joined.shape)

    # Pipeline bilan mos physical completeness grid.
    # Eski pipeline g_min/g_max ustunlarini kutgani uchun F606W/F814W magnitude binlarini shu nomda ham beramiz.
    grids = []

    # Radius binlari: HST field ichida 6 radial bin
    rmax = np.nanpercentile(joined["R_deg"], 99.5)
    r_edges = np.linspace(0.0, rmax, 7)

    for filt in ["F606W", "F814W"]:
        sub = joined[joined["filter"] == filt].copy()

        # Magnitude binlari: 0.5 mag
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

                C = n_rec / n_inj
                C_good = n_good / n_inj

                grids.append({
                    "r_min_deg": r0,
                    "r_max_deg": r1,

                    # Pipeline compatibility:
                    # g_min/g_max nomlari saqlanadi, lekin bu yerda ular AST input magnitude binidir.
                    "g_min": m0,
                    "g_max": m1,
                    "C": C,
                    "n_obs": n_inj,
                    "physical_flag": 1,
                    "method": "MGCS_HST_artificial_star_injection_recovery",
                    "source": "FSR-1716.zip; ARTIFICIAL/ASTRO.IO + ACSWFC PHOT.IO",

                    # Extra physical metadata:
                    "cluster": "FSR-1716",
                    "filter": filt,
                    "mag_min": m0,
                    "mag_max": m1,
                    "n_injected": n_inj,
                    "n_recovered": n_rec,
                    "n_recovered_good": n_good,
                    "C_good": C_good,
                    "instrument": "ACSWFC",
                    "notes": "C uses mo>0 and fo/go>0; C_good additionally requires |mo-mi|<0.75 mag"
                })

    grid = pd.DataFrame(grids)

    grid.to_csv(GRID_OUT, index=False)

    print("\nPhysical AST completeness grid saved:")
    print(GRID_OUT)
    print("Grid shape:", grid.shape)
    print(grid.head(20).to_string(index=False))

    print("\nSummary by filter:")
    print(
        grid.groupby("filter")[["C", "C_good", "n_injected"]]
        .agg(["count", "median", "min", "max"])
        .to_string()
    )

    print("\nDONE.")
    print("Final physical AST file:")
    print(GRID_OUT)


if __name__ == "__main__":
    main()