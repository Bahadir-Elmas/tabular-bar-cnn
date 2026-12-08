"""Tüm deneylerin ortak ayarları. Değiştirirseniz bölmeleri yeniden üretin."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# İndirdiğiniz veri klasörlerinin üst klasörü (ör. D:\veri_setleri). Ortam değişkeniyle de verilebilir.
DATA_ROOT = Path(os.environ.get("TABIMG_DATA", ROOT / "data_raw"))
CACHE = ROOT / "cache"
SPLITS = ROOT / "splits"

BASE_SEED = 2026

# Protokol (2024 makalesindeki gibi): SSS ve 10 katlı CV, her ikisi 10 kez tekrarlı.
N_REPEATS_SSS = 10      # 10 farklı rastgele %90/%10 bölme
SSS_TEST_SIZE = 0.10
N_FOLDS = 10
N_REPEATS_CV = 10       # 10 kat x 10 tekrar = 100 katman

# Nadir sınıf politikası: bu sayıdan az örneği olan sınıflar çıkarılır (10 katlı CV için gerekli).
MIN_CLASS_COUNT = 10
# Alt örneklemede her sınıfa en az bu kadar örnek ayrılır (sınıf sayısı izin verdiği kadar).
CAP_CLASS_FLOOR = 20
DEFAULT_CAP = 5000      # Büyük veri setleri için en fazla satır (None: sınırsız)
