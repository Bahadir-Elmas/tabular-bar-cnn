"""DATA_ROOT altındaki veri klasörlerini tarar; dosya adı, boyut, son sütun ve olası hedef bilgisini yazar.
Kullanım (anahtar kelime vermezseniz hepsini tarar):
    set "TABIMG_DATA=C:\\...\\Veri Setleri"
    python inspect_local.py Durum Stress Pistachio Pumpkin Raisin Rice > inceleme.txt
"""
import sys

import pandas as pd

import config

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXT = {".csv", ".xlsx", ".xls", ".data", ".txt"}
SKIP_NAME = ("link", "names", "info", "readme", "citation", "veri_set", "adaylar", "makaledeki", "literaturde",
             "dusuk_boyutlu", "karma_tipli", "yuksek_boyutlu", "cok_siniflu", "secim")
keys = [k.lower() for k in sys.argv[1:]]

root = config.DATA_ROOT
if not root.exists():
    sys.exit(f"Klasör yok: {root}")


def is_data(f):
    return f.is_file() and f.suffix.lower() in EXT and not any(s in f.name.lower() for s in SKIP_NAME)


def has_data(p):
    return any(is_data(f) for f in p.iterdir())


folders = sorted(p for p in root.rglob("*") if p.is_dir() and has_data(p)
                 and (not keys or any(k in str(p.relative_to(root)).lower() for k in keys)))
if not folders:
    print("Eşleşen klasör bulunamadı. Anahtar kelimeler:", keys or "(yok)")
for folder in folders:
    print("=" * 70)
    print(str(folder.relative_to(root)))
    for f in [p for p in sorted(folder.iterdir()) if is_data(p)][:6]:
        try:
            if f.suffix.lower() in (".xlsx", ".xls"):
                df = pd.read_excel(f)
            else:
                df = pd.read_csv(f, sep=None, engine="python", nrows=5000)
        except Exception as e:
            print(f"  {f.name}: okunamadı ({e!r})")
            continue
        last = df.columns[-1]
        vc = df[last].value_counts(dropna=False).head(6).to_dict()
        print(f"  {f.name}: {df.shape[0]} satır (ilk 5000'e kadar) x {df.shape[1]} sütun")
        print(f"    sütunlar: {list(df.columns[:8])}{' ...' if df.shape[1] > 8 else ''}")
        print(f"    son sütun: {last!r}, tür={df[last].dtype}, benzersiz={df[last].nunique()}, en sık={vc}")
