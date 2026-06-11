# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 15:59:01 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import sys
import site
import time
import pandas as pd

USER_SITE = site.getusersitepackages()
if USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)

import pyvo

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "mgcs"
OUT.mkdir(exist_ok=True)

TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"
TABLE_PHOT = '"J/A+A/709/A140/phot"'
TARGET_CLUSTER = "FSR-1716"

ASTRO_PATH = OUT / "FSR1716_MGCS_HST_astrometry_PM_raw.csv"
RAW_OUT = OUT / "FSR1716_MGCS_HST_photometry_raw.csv"
FINAL_OUT = OUT / "FSR1716_MGCS_HST_photometry.csv"
CHUNK_DIR = OUT / "phot_chunks_FSR1716"
CHUNK_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 500
MAX_RETRIES = 5
WAIT_SECONDS = 40

svc = pyvo.dal.TAPService(TAP_URL)


def run_tap(adql, maxrec=20000):
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"Attempt {attempt}/{MAX_RETRIES}")
        try:
            result = svc.search(adql, maxrec=maxrec)
            return result.to_table().to_pandas()
        except Exception as e:
            print("Sync failed:", type(e).__name__, str(e)[:300])

            try:
                print("Trying async...")
                job = svc.submit_job(adql, maxrec=maxrec)
                job.run()
                job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=900)

                print("Async phase:", job.phase)

                if job.phase == "COMPLETED":
                    result = job.fetch_result()
                    return result.to_table().to_pandas()
            except Exception as e2:
                print("Async failed:", type(e2).__name__, str(e2)[:300])

        if attempt < MAX_RETRIES:
            print(f"Waiting {WAIT_SECONDS} s...")
            time.sleep(WAIT_SECONDS)

    raise RuntimeError("TAP query failed after all retries.")


def download_photometry():
    astro = pd.read_csv(ASTRO_PATH)

    ids = astro["Id"].dropna().astype(int).unique()
    ids = sorted(ids)

    print("Unique FSR-1716 IDs:", len(ids))
    print("Chunk size:", CHUNK_SIZE)

    chunk_files = []

    for start in range(0, len(ids), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(ids))
        chunk = ids[start:stop]

        chunk_file = CHUNK_DIR / f"phot_FSR1716_{start:06d}_{stop:06d}.csv"

        if chunk_file.exists() and chunk_file.stat().st_size > 50:
            print("Already exists, skipping:", chunk_file.name)
            chunk_files.append(chunk_file)
            continue

        id_list = ",".join(map(str, chunk))

        adql = f"""
        SELECT *
        FROM {TABLE_PHOT}
        WHERE "Cluster" = '{TARGET_CLUSTER}'
        AND "Id" IN ({id_list})
        """

        print("\n==========================================")
        print(f"Chunk {start}--{stop}")
        print("ADQL preview:")
        print(adql[:800])

        try:
            df = run_tap(adql, maxrec=50000)
        except Exception as e:
            print("Chunk failed:", start, stop, type(e).__name__, e)
            continue

        df.to_csv(chunk_file, index=False)
        chunk_files.append(chunk_file)

        print("Saved:", chunk_file)
        print("Rows:", len(df))

    if not chunk_files:
        raise RuntimeError("No photometry chunks downloaded.")

    print("\nCombining chunks...")
    frames = []
    for f in chunk_files:
        try:
            d = pd.read_csv(f)
            if len(d) > 0:
                frames.append(d)
        except Exception as e:
            print("Cannot read chunk:", f, e)

    if not frames:
        raise RuntimeError("All chunks are empty.")

    raw = pd.concat(frames, ignore_index=True).drop_duplicates()
    raw.to_csv(RAW_OUT, index=False)

    print("Raw photometry saved:", RAW_OUT)
    print("Raw shape:", raw.shape)
    print("Columns:", list(raw.columns))

    if "Filter" in raw.columns:
        print("\nFilter counts:")
        print(raw["Filter"].astype(str).value_counts())

    if "Inst" in raw.columns:
        print("\nInstrument counts:")
        print(raw["Inst"].astype(str).value_counts())

    return raw


def convert_long_to_wide(raw):
    df = raw.copy()

    required = ["Cluster", "Id", "Inst", "Filter", "m"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in phot table: {missing}")

    df["Filter"] = df["Filter"].astype(str)
    df["Inst"] = df["Inst"].astype(str)

    # F606W/F814W asosiy optical lower-MS filterlari
    use = df[df["Filter"].str.contains("F606W|F814W", case=False, regex=True)].copy()

    if len(use) == 0:
        print("WARNING: F606W/F814W topilmadi. Hamma filterlar saqlanadi.")
        use = df.copy()

    index_cols = ["Cluster", "Id", "Inst"]

    mag = use.pivot_table(
        index=index_cols,
        columns="Filter",
        values="m",
        aggfunc="first"
    ).reset_index()

    if "sm" in use.columns:
        err = use.pivot_table(
            index=index_cols,
            columns="Filter",
            values="sm",
            aggfunc="first"
        ).reset_index()

        err = err.rename(
            columns={c: f"{c}_err" for c in err.columns if c not in index_cols}
        )
        wide = pd.merge(mag, err, on=index_cols, how="left")
    else:
        wide = mag

    astro = pd.read_csv(ASTRO_PATH)

    merged = pd.merge(
        astro,
        wide,
        on=["Cluster", "Id"],
        how="inner"
    )

    # Standart pipeline ustunlari
    rename = {}

    if "_RA.icrs" in merged.columns:
        rename["_RA.icrs"] = "ra"
    if "_DE.icrs" in merged.columns:
        rename["_DE.icrs"] = "dec"

    if "pmRAc" in merged.columns:
        rename["pmRAc"] = "pmra_masyr"
    elif "pmRA" in merged.columns:
        rename["pmRA"] = "pmra_masyr"

    if "pmDEc" in merged.columns:
        rename["pmDEc"] = "pmdec_masyr"
    elif "pmDE" in merged.columns:
        rename["pmDE"] = "pmdec_masyr"

    if "e_pmRAc" in merged.columns:
        rename["e_pmRAc"] = "e_pmra_masyr"
    elif "e_pmRA" in merged.columns:
        rename["e_pmRA"] = "e_pmra_masyr"

    if "e_pmDEc" in merged.columns:
        rename["e_pmDEc"] = "e_pmdec_masyr"
    elif "e_pmDE" in merged.columns:
        rename["e_pmDE"] = "e_pmdec_masyr"

    merged = merged.rename(columns=rename)

    # F606W/F814W nomlarini standartlashtirish
    for c in list(merged.columns):
        cs = str(c)
        if cs.upper() == "F606W":
            merged = merged.rename(columns={c: "F606W"})
        if cs.upper() == "F814W":
            merged = merged.rename(columns={c: "F814W"})
        if cs.upper() == "F606W_ERR":
            merged = merged.rename(columns={c: "F606W_err"})
        if cs.upper() == "F814W_ERR":
            merged = merged.rename(columns={c: "F814W_err"})

    merged["source_id"] = merged["Cluster"].astype(str) + "_" + merged["Id"].astype(str)

    preferred = [
        "source_id", "Cluster", "Id", "Inst",
        "ra", "dec", "x", "y",
        "pmra_masyr", "pmdec_masyr",
        "e_pmra_masyr", "e_pmdec_masyr",
        "GaiaDR3",
        "F606W", "F814W", "F606W_err", "F814W_err"
    ]

    available = [c for c in preferred if c in merged.columns]
    remaining = [c for c in merged.columns if c not in available]

    final = merged[available + remaining].copy()
    final.to_csv(FINAL_OUT, index=False)

    print("\nFinal HST photometry saved:", FINAL_OUT)
    print("Final shape:", final.shape)
    print("Final columns:", list(final.columns))

    if "F606W" in final.columns:
        print("Finite F606W:", final["F606W"].notna().sum())
    if "F814W" in final.columns:
        print("Finite F814W:", final["F814W"].notna().sum())
    if "pmra_masyr" in final.columns:
        print("Finite PM:", final["pmra_masyr"].notna().sum())

    return final


def main():
    raw = download_photometry()
    final = convert_long_to_wide(raw)

    print("\nDONE.")
    print("Use this in main pipeline:")
    print(r"--hst-photometry mgcs/FSR1716_MGCS_HST_photometry.csv")


if __name__ == "__main__":
    main()