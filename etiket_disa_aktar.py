"""archcv analizi icin: her veri setinin sinif etiketlerini (y) results/archcv/probs/<key>/y.npy olarak kaydeder.
Kullanim: python etiket_disa_aktar.py --keys iris,wine,heart,dermatology,libras,german"""
import argparse
import numpy as np
import config
import splits as S

ap = argparse.ArgumentParser()
ap.add_argument("--keys", required=True)
ap.add_argument("--out", default="archcv")
a = ap.parse_args()
for key in a.keys.split(","):
    y = np.asarray(S.load_splits(key)["y"])
    d = config.ROOT / "results" / a.out / "probs" / key
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "y.npy", y)
    print(f"{key}: {len(y)} etiket kaydedildi")
