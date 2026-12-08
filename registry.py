"""Aday veri setleri. protocol: full | light | extended
  full     -> tüm ağlar, tüm grafik türleri, tam protokol
  light    -> tek ağ, azaltılmış tekrar (destekleyici)
  extended -> genişletilmiş karşılaştırma için ek adaylar (kapasite elverirse)
source: uci (ucimlrepo, id) | openml (id) | local (DATA_ROOT/ref klasörü) | sklearn (testler)
'local' kayıtlar için `file` ve `target` alanlarını inspect_local.py çıktısına göre doldurun.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Spec:
    key: str
    name: str
    source: str
    ref: str
    tier: str                      # old | new | extended
    protocol: str                  # full | light | extended
    cap: Optional[int] = 5000
    target: Optional[str] = None   # hedef sütun adı (None: UCI'de ilk hedef, yerelde son sütun)
    file: Optional[str] = None     # yerel dosya (ref klasörüne göre)
    sep: Optional[str] = None
    drop: List[str] = field(default_factory=list)
    target_bins: Optional[List[float]] = None   # sayısal hedefi sınıflara böler
    groups: Optional[str] = None   # sızıntıyı önlemek için gruplama sütunu (aynı kişi/hayvan)
    note: str = ""


def U(key, name, uid, tier, protocol, cap=5000, **kw):
    return Spec(key, name, "uci", str(uid), tier, protocol, cap, **kw)


def L(key, name, folder, tier="old", protocol="full", cap=None, **kw):
    return Spec(key, name, "local", folder, tier, protocol, cap, **kw)


def O(key, name, oid, tier, protocol, cap=5000, **kw):
    return Spec(key, name, "openml", str(oid), tier, protocol, cap, **kw)


SPECS: List[Spec] = [
    # ---- 2024 makalesindeki 9 veri seti (tüm satırlar; cap yok) ----
    U("dry_bean", "Dry Bean", 602, "old", "full", cap=None),
    L("durum_wheat", "Durum Wheat", "Durum_Wheat_Dataset", file="Dataset3-Durum Wheat Features/Durum Wheat Features.xlsx",
      target="Target", note="9000 satır, 236 özellik (Dataset3). 2024 makalesindeki sürümle aynı mı kontrol edin."),
    U("early_diabetes", "Early Stage Diabetes Risk", 529, "old", "full", cap=None),
    L("human_stress", "Human Stress Detection", "Human Stress Detection", file="Stress-Lysis.csv", target="Stress Level",
      note="2001 satır, 3 özellik, 3 sınıf"),
    U("mushroom", "Mushroom", 73, "old", "full", cap=None),
    L("pistachio", "Pistachio", "Pistachio_Image_Dataset",
      file="Pistachio_28_Features_Dataset/Pistachio_28_Features_Dataset.xlsx", note="28 özellikli sürüm"),
    L("pumpkin", "Pumpkin Seeds", "Pumpkin_Seeds_Dataset", file="Pumpkin_Seeds_Dataset.xlsx"),
    L("raisin", "Raisin", "Raisin_Dataset", file="Raisin_Dataset.xlsx"),
    L("rice", "Rice (Cammeo-Osmancik)", "Rice_Dataset_Commeo_and_Osmancik", file="Rice_Cammeo_Osmancik.xlsx"),
    # ---- Yeni, tam protokol (8) ----
    U("iris", "Iris", 53, "new", "full"),
    U("wine", "Wine", 109, "new", "full"),
    U("bcw", "Breast Cancer Wisconsin (Original)", 15, "new", "full"),
    U("german", "Statlog German Credit", 144, "new", "full"),
    U("heart", "Heart Disease", 45, "new", "full"),
    U("credit", "Credit Approval", 27, "new", "full"),
    U("spambase", "Spambase", 94, "new", "full"),
    U("secom", "SECOM", 179, "new", "full"),
    # ---- Yeni, hafif protokol (6) ----
    U("adult", "Adult (Census Income)", 2, "new", "light"),
    U("cmc", "Contraceptive Method Choice", 30, "new", "light"),
    U("dermatology", "Dermatology", 33, "new", "light"),
    U("libras", "Libras Movement", 181, "new", "light"),
    U("car", "Car Evaluation", 19, "new", "light"),
    U("yeast", "Yeast", 110, "new", "light"),
]

BY_KEY = {s.key: s for s in SPECS}
assert len(BY_KEY) == len(SPECS), "tekrarlı anahtar"
