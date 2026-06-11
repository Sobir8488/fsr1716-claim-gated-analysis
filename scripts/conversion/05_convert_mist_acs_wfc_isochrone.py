# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 17:13:00 2026

@author: USER
"""

# -*- coding: utf-8 -*-
from pathlib import Path
import tarfile
import re
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\USER\Desktop")
ISO_DIR = ROOT / "isochrones"
ISO_DIR.mkdir(exist_ok=True)

ARCHIVE = ISO_DIR / "MIST_v1p2_HST_ACSWFC_raw.txz"
EXTRACT_DIR = ISO_DIR / "MIST_v1p2_HST_ACSWFC_extracted"

OUT_ISO = ISO_DIR / "FSR1716_MIST_F606W_F814W.csv"

# FSR-1716 uchun maqsad parametrlar
TARGET_FEH = -1.50
TARGET_LOGAGE = 10.079  # ~12 Gyr

# MUHIM:
# Agar literature_params ichida aniq masofa/extinction bo'lsa, final maqola uchun shu qiymatlarni kiriting.
# Hozircha official isochrone gate ochilishi uchun DM qo'shiladi; extinctionni keyin aniq qiymat bilan yangilang.
D_KPC = 7.5
DM0 = 5.0 * np.log10(D_KPC * 1000.0) - 5.0

# Agar isochrone apparent CMDga moslanishi kerak bo'lsa, extinction qo'shiladi.
# Final natija uchun FSR-1716 literature reddening asosida yangilang.
A_F606W = 0.0
A_F814W = 0.0


def extract_archive():
    if not ARCHIVE.exists():
        raise FileNotFoundError(f"Archive topilmadi: {ARCHIVE}")

    EXTRACT_DIR.mkdir(exist_ok=True)

    already = list(EXTRACT_DIR.rglob("*.cmd")) + list(EXTRACT_DIR.rglob("*.iso"))
    if already:
        print("Archive oldin extract qilingan ko'rinadi.")
        print("Existing table files:", len(already))
        return

    print("Extracting archive:", ARCHIVE)
    with tarfile.open(ARCHIVE, "r:*") as tar:
        tar.extractall(EXTRACT_DIR)

    print("Extracted to:", EXTRACT_DIR)


def parse_feh_from_name(path):
    """
    MIST filename ichidan feh_m150 yoki feh_m1.50 kabi qiymatni ajratadi.
    """
    name = path.name.lower()
    m = re.search(r"feh_([mp])([0-9]+(?:\.[0-9]+)?)", name)

    if not m:
        return None

    sign = -1.0 if m.group(1) == "m" else 1.0
    raw = m.group(2)

    if "." in raw:
        val = float(raw)
    else:
        # MIST nomlashda m150 odatda -1.50 degani
        if len(raw) >= 3:
            val = float(raw) / 100.0
        elif len(raw) == 2:
            val = float(raw) / 10.0
        else:
            val = float(raw)

    return sign * val


def find_best_cmd_file():
    files = []
    for pattern in ["*.cmd", "*.iso.cmd", "*.txt", "*.dat"]:
        files.extend(EXTRACT_DIR.rglob(pattern))

    files = sorted(set(files))

    if not files:
        raise FileNotFoundError("Extract qilingan papkada .cmd/.iso.cmd fayl topilmadi.")

    candidates = []
    for f in files:
        feh = parse_feh_from_name(f)
        if feh is not None:
            candidates.append((abs(feh - TARGET_FEH), feh, f))

    if not candidates:
        print("Fayl nomidan [Fe/H] ajratilmadi. Birinchi 20 fayl:")
        for f in files[:20]:
            print(f)
        raise RuntimeError("MIST [Fe/H] faylini avtomatik tanlab bo'lmadi.")

    candidates.sort(key=lambda x: x[0])

    print("\nClosest metallicity files:")
    for diff, feh, f in candidates[:10]:
        print(f"[Fe/H]={feh:+.2f}, diff={diff:.3f}, file={f.name}")

    best = candidates[0][2]
    print("\nSelected file:", best)
    return best


def read_mist_cmd(path):
    header = None

    with open(path, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            s = line.strip()
            if not s.startswith("#"):
                continue

            clean = s.lstrip("#").strip()
            tokens = clean.split()

            if "EEP" in tokens and "initial_mass" in tokens and "star_mass" in tokens:
                header = tokens
                break

    if header is None:
        raise RuntimeError("MIST header topilmadi. Fayl boshidagi 40 qatorni tekshirish kerak.")

    print("\nDetected header:")
    print(header)

    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        names=header,
        engine="python"
    )

    print("Raw table shape:", df.shape)
    return df


def choose_column(cols, preferred, must_contain=None):
    for p in preferred:
        if p in cols:
            return p

    if must_contain:
        for c in cols:
            cl = str(c).lower()
            if all(x.lower() in cl for x in must_contain):
                return c

    return None


def main():
    extract_archive()

    cmd_file = find_best_cmd_file()
    df = read_mist_cmd(cmd_file)

    cols = list(df.columns)

    age_col = choose_column(cols, ["log10_isochrone_age_yr", "logAge", "log_age"], ["age"])
    mass_col = choose_column(cols, ["star_mass", "initial_mass", "mass"], ["mass"])

    # ACS/WFC ni tanlaymiz, HRC emas.
    f606_col = choose_column(
        cols,
        ["ACS_WFC_F606W", "HST_ACS_WFC_F606W", "F606W"],
        ["wfc", "f606w"]
    )

    f814_col = choose_column(
        cols,
        ["ACS_WFC_F814W", "HST_ACS_WFC_F814W", "F814W"],
        ["wfc", "f814w"]
    )

    print("\nDetected columns:")
    print("age_col  =", age_col)
    print("mass_col =", mass_col)
    print("f606_col =", f606_col)
    print("f814_col =", f814_col)

    if age_col is None or mass_col is None or f606_col is None or f814_col is None:
        print("\nAll columns:")
        print(cols)
        raise RuntimeError("Kerakli ustunlar topilmadi.")

    df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
    df[mass_col] = pd.to_numeric(df[mass_col], errors="coerce")
    df[f606_col] = pd.to_numeric(df[f606_col], errors="coerce")
    df[f814_col] = pd.to_numeric(df[f814_col], errors="coerce")

    available_ages = np.sort(df[age_col].dropna().unique())
    closest_age = available_ages[np.argmin(np.abs(available_ages - TARGET_LOGAGE))]

    print("\nTarget logAge:", TARGET_LOGAGE)
    print("Closest available logAge:", closest_age)
    print("Age difference:", abs(closest_age - TARGET_LOGAGE))

    iso = df[np.isclose(df[age_col], closest_age)].copy()

    out = pd.DataFrame({
        "mass": iso[mass_col],
        "F606W": iso[f606_col] + DM0 + A_F606W,
        "F814W": iso[f814_col] + DM0 + A_F814W,
        "F606W_abs": iso[f606_col],
        "F814W_abs": iso[f814_col],
        "logAge": iso[age_col],
    })

    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out.sort_values("mass").drop_duplicates(subset=["mass", "F606W", "F814W"])

    out["isochrone_family"] = "MIST_v1.2_HST_ACSWFC"
    out["official_isochrone"] = True
    out["selected_feh"] = parse_feh_from_name(cmd_file)
    out["target_feh"] = TARGET_FEH
    out["target_logAge"] = TARGET_LOGAGE
    out["selected_logAge"] = closest_age
    out["distance_kpc"] = D_KPC
    out["DM0"] = DM0
    out["A_F606W"] = A_F606W
    out["A_F814W"] = A_F814W
    out["source_file"] = cmd_file.name

    out.to_csv(OUT_ISO, index=False)

    print("\nSaved official pipeline isochrone:")
    print(OUT_ISO)
    print("Rows:", len(out))
    print("Mass range:", out["mass"].min(), out["mass"].max())
    print("Mass baseline:", out["mass"].max() - out["mass"].min())

    print("\nHead:")
    print(out.head(10).to_string(index=False))

    print("\nTail:")
    print(out.tail(10).to_string(index=False))


if __name__ == "__main__":
    main()