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

ASTRO_PATH = OUT / "FSR1716_MGCS_HST_astrometry_PM_raw.csv"

# Avval faqat test. Juda katta so'rov yubormaymiz.
N_TEST_IDS = 100
CHUNK_SIZE = 50
MAX_RETRIES = 4
WAIT_SECONDS = 30

svc = pyvo.dal.TAPService(TAP_URL)


def run_tap_async(adql, maxrec=50000):
    """
    Avval synchronous TAP urinadi.
    Agar VizieR band bo'lsa, asynchronous TAP job ochadi.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"\nAttempt {attempt}/{MAX_RETRIES}")
        print("ADQL preview:")
        print(adql[:1200])

        try:
            result = svc.search(adql, maxrec=maxrec)
            return result.to_table().to_pandas()

        except Exception as e:
            msg = str(e)
            print("Sync TAP failed:", type(e).__name__, msg[:500])

            try:
                print("Trying async TAP job...")
                job = svc.submit_job(adql, maxrec=maxrec)
                job.run()
                job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=900)

                print("Async phase:", job.phase)

                if job.phase == "COMPLETED":
                    result = job.fetch_result()
                    return result.to_table().to_pandas()

                print("Async did not complete. Phase:", job.phase)

            except Exception as e2:
                print("Async TAP failed:", type(e2).__name__, str(e2)[:500])

        if attempt < MAX_RETRIES:
            print(f"Waiting {WAIT_SECONDS} seconds before retry...")
            time.sleep(WAIT_SECONDS)

    raise RuntimeError("TAP query failed after all retries.")


def main():
    print("Reading astro:", ASTRO_PATH)

    astro = pd.read_csv(ASTRO_PATH)

    print("Astro rows:", len(astro))
    print("Astro columns:", list(astro.columns))

    ids = astro["Id"].dropna().astype(int).unique()
    print("Unique FSR-1716 IDs:", len(ids))

    ids = ids[:N_TEST_IDS]
    print("Testing first IDs:", len(ids))

    all_chunks = []

    for i in range(0, len(ids), CHUNK_SIZE):
        chunk = ids[i:i + CHUNK_SIZE]
        id_list = ",".join(map(str, chunk))

        adql = f"""
        SELECT *
        FROM {TABLE_PHOT}
        WHERE "Id" IN ({id_list})
        """

        print(f"\nChunk {i // CHUNK_SIZE + 1}: IDs {i + 1}--{i + len(chunk)}")

        try:
            df = run_tap_async(adql, maxrec=50000)
        except Exception as e:
            print("Chunk failed:", type(e).__name__, e)
            continue

        print("Returned rows:", len(df))
        print("Columns:", list(df.columns))

        if len(df) > 0:
            print(df.head(10).to_string(index=False))
            all_chunks.append(df)

            if "Cluster" in df.columns:
                print("Cluster values:")
                print(df["Cluster"].dropna().astype(str).value_counts().head(20))

    if not all_chunks:
        print("\nNo photometry rows returned.")
        return

    out = pd.concat(all_chunks, ignore_index=True).drop_duplicates()

    outpath = OUT / "FSR1716_MGCS_phot_by_ids_test.csv"
    out.to_csv(outpath, index=False)

    print("\nSaved:", outpath)
    print("Final shape:", out.shape)

    if "Cluster" in out.columns:
        print("\nFinal Cluster values:")
        print(out["Cluster"].dropna().astype(str).value_counts().head(50))


if __name__ == "__main__":
    main()