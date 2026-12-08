"""TabPFN için girdi hazırlığı. tabimg ortamında çalışır; yalnızca okur ve tabpfn_girdi klasörünü yazar.

Var olan sonuç, özellik ve bölme dosyalarına dokunmaz.
Her veri setinde cv-r0'ın 10 dış katı kullanılır (görüntü yöntemleriyle aynı katlar). Kodlama, klasik tablo
yöntemleriyle (eval_tabular.py) AYNIDIR: TabularEncoder her katta YALNIZCA eğitim satırlarıyla öğrenilir
(kategorikler 1..n, medyan/mod doldurma, min-maks). Kategorik sütunların sırası da kaydedilir; TabPFN bunları
kategorik olarak işler.

Çıktı: tabpfn_girdi/<anahtar>.npz  (y, K, kategorik sütunlar ve her kat için eğitim/test indisleri, kodlanmış
matrisler ve tohum). Bu dosyalar ayrı 'tabpfn' ortamında eval_tabpfn.py ile okunur; o ortamda pandas pickle
dosyalarına gerek kalmaz.

Kullanım:
  python tabpfn_hazirla.py                 # 23 veri seti (protokol full + light)
  python tabpfn_hazirla.py --keys iris     # yalnızca seçilenler
  python tabpfn_hazirla.py --yeniden       # var olan girdileri baştan üret
"""
import argparse
import os

import numpy as np

import config
import splits as S
from loaders import prepare, seed_for
from preprocess import TabularEncoder
from registry import SPECS, BY_KEY

ap = argparse.ArgumentParser()
ap.add_argument("--keys", default="")
ap.add_argument("--yeniden", action="store_true")
a = ap.parse_args()

out = config.ROOT / "tabpfn_girdi"
out.mkdir(exist_ok=True)
specs = [BY_KEY[k] for k in a.keys.split(",") if k] if a.keys else [s for s in SPECS if s.protocol in ("full", "light")]
print(f"{len(specs)} veri seti -> {out}", flush=True)
for sp in specs:
    hedef = out / f"{sp.key}.npz"
    if hedef.exists() and not a.yeniden:
        print(f"[atla] {sp.key}: hazır", flush=True)
        continue
    payload = S.load_splits(sp.key)
    prep = prepare(sp)
    y = np.asarray(payload["y"], dtype=np.int64)
    assert np.array_equal(y, prep.y), f"{sp.key}: etiketler bölme dosyasıyla uyuşmuyor"
    K = int(y.max()) + 1
    folds = [f for f in S.iter_folds(payload, "cv") if f[0].startswith("cv-r0-")]
    assert len(folds) == 10, (sp.key, len(folds))
    d = {"y": y, "K": np.array(K), "fids": np.array([f[0] for f in folds])}
    cat = None
    for fid, tr, te in folds:
        enc = TabularEncoder().fit(prep.X.iloc[tr])
        c = [enc.cols_.index(col) for col in enc.cat_]
        assert cat is None or cat == c, (sp.key, "kategorik sütunlar katlar arasında farklı")
        cat = c
        d[f"{fid}__tr"] = np.asarray(tr, dtype=np.int64)
        d[f"{fid}__te"] = np.asarray(te, dtype=np.int64)
        d[f"{fid}__Xtr"] = enc.transform(prep.X.iloc[tr])
        d[f"{fid}__Xte"] = enc.transform(prep.X.iloc[te])
        d[f"{fid}__seed"] = np.array(seed_for(sp.key, "fit", fid), dtype=np.int64)
    d["cat"] = np.array(cat, dtype=np.int64)
    tmp = out / f"{sp.key}.yarim.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, hedef)
    print(f"[tamam] {sp.key}: n={len(y)} özellik={prep.X.shape[1]} sınıf={K} kategorik={len(cat)}", flush=True)
print("BITTI", flush=True)
