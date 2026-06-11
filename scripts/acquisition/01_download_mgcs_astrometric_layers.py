import sys
import site
from pathlib import Path
import pandas as pd

USER_SITE = site.getusersitepackages()
if USER_SITE not in sys.path:
    sys.path.insert(0, USER_SITE)

from astroquery.vizier import Vizier

ROOT = Path(r"C:\Users\USER\Desktop")
OUT = ROOT / "mgcs"
OUT.mkdir(exist_ok=True)

Vizier.ROW_LIMIT = -1
Vizier.TIMEOUT = 300

CATALOG_BASE = "J/A+A/709/A140"

TARGET_NAMES = [
    "FSR1716",
    "FSR 1716",
    "FSR-1716",
    "VVV-GC05",
    "VVV GC05",
    "VVV-GC5",
    "VVV GC5",
]

TABLES = {
    "astroinf": f"{CATALOG_BASE}/astroinf",
    "astro": f"{CATALOG_BASE}/astro",
    "phot": f"{CATALOG_BASE}/phot",
    "photzp": f"{CATALOG_BASE}/photzp",
    "list": f"{CATALOG_BASE}/list",
}

def save_df(df, filename):
    path = OUT / filename
    df.to_csv(path, index=False)
    print("Saved:", path, "rows=", len(df), "cols=", len(df.columns))
    return path

def query_table_by_cluster(table_id, target_names):
    all_rows = []

    for target in target_names:
        print(f"Trying {table_id} with Cluster={target!r}")
        try:
            v = Vizier(columns=["*"], row_limit=-1)
            result = v.query_constraints(catalog=table_id, Cluster=target)
            if len(result) > 0:
                df = result[0].to_pandas()
                df["query_target"] = target
                all_rows.append(df)
                print("  found rows:", len(df))
            else:
                print("  no rows")
        except Exception as e:
            print("  failed:", type(e).__name__, e)

    if not all_rows:
        return pd.DataFrame()

    out = pd.concat(all_rows, ignore_index=True)
    out = out.drop_duplicates()
    return out

def query_table_by_sname(table_id, target_names):
    all_rows = []

    for target in target_names:
        print(f"Trying {table_id} with SName={target!r}")
        try:
            v = Vizier(columns=["*"], row_limit=-1)
            result = v.query_constraints(catalog=table_id, SName=target)
            if len(result) > 0:
                df = result[0].to_pandas()
                df["query_target"] = target
                all_rows.append(df)
                print("  found rows:", len(df))
            else:
                print("  no rows")
        except Exception as e:
            print("  failed:", type(e).__name__, e)

    if not all_rows:
        return pd.DataFrame()

    out = pd.concat(all_rows, ignore_index=True)
    out = out.drop_duplicates()
    return out

def main():
    print("Output folder:", OUT)

    # 1) Avval astroinf ichidan FSR 1716 metadata topamiz
    astroinf = query_table_by_cluster(TABLES["astroinf"], TARGET_NAMES)
    if astroinf.empty:
        astroinf = query_table_by_sname(TABLES["astroinf"], TARGET_NAMES)

    if not astroinf.empty:
        save_df(astroinf, "FSR1716_MGCS_astroinf.csv")
        print("\nastroinf columns:", list(astroinf.columns))
        print(astroinf.to_string(index=False))
    else:
        print("FSR1716 astroinf topilmadi. Target nomi boshqacha bo'lishi mumkin.")

    # 2) Photometry jadvali
    phot = query_table_by_cluster(TABLES["phot"], TARGET_NAMES)
    if not phot.empty:
        save_df(phot, "FSR1716_MGCS_HST_photometry_raw.csv")
    else:
        print("FSR1716 photometry Cluster bo'yicha topilmadi.")

    # 3) Astrometry / PM jadvali
    astro = query_table_by_cluster(TABLES["astro"], TARGET_NAMES)
    if not astro.empty:
        save_df(astro, "FSR1716_MGCS_HST_astrometry_PM_raw.csv")
    else:
        print("FSR1716 astrometry/PM Cluster bo'yicha topilmadi.")

    # 4) Zeropoint jadvali
    photzp = query_table_by_cluster(TABLES["photzp"], TARGET_NAMES)
    if not photzp.empty:
        save_df(photzp, "FSR1716_MGCS_photometric_zeropoints.csv")
    else:
        print("FSR1716 photzp Cluster bo'yicha topilmadi.")

    # 5) File list jadvali — bu yerda AST yoki qo'shimcha fayllar bo'lishi mumkin
    filelist = query_table_by_cluster(TABLES["list"], TARGET_NAMES)
    if not filelist.empty:
        save_df(filelist, "FSR1716_MGCS_file_list.csv")
        print("\nFile list:")
        print(filelist.to_string(index=False))
    else:
        print("FSR1716 file list Cluster bo'yicha topilmadi.")

    print("\nDONE.")

if __name__ == "__main__":
    main()