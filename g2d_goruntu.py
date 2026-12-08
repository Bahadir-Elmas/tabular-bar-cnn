"""Kat bazlı ölçekleme duyarlılık analizi için 64x64 çubuk görüntüleri (dizüstünde üretilir, kümeye yüklenir).

İki deney kolu; hepsi cv-r0'ın 10 dış katı için ve ana deneyle AYNI çizim koduyla (charts.render_batch) üretilir:
  1) <anahtar>/bar_multi.npz             çok renkli çubuk, ön işleme tüm satırlardan (ana deneydeki görüntülerin aynısı;
                                         TRUBA'da kontrol kolu: aynı makinede karşılaştırma için)
  2) <anahtar>/bar_multi__<kat>.npz      çok renkli çubuk; min-maks aralığı, medyan/mod ve kategori kodları YALNIZCA o dış
                                         katın eğitim satırlarından öğrenilir, test değerleri [0,1] aralığına kırpılır
                                         (kat bazlı ölçekleme duyarlılık analizi; 10 dosya)
Dosya biçimi arch_cv.py --img-dir ile aynıdır: X uint8 [n, 64, 64, 3].

Güvenlik: var olan hiçbir dosyaya dokunmaz; yalnızca g2d_img64 klasörünü yazar. Yarıda kalırsa aynı komut kaldığı
yerden devam eder (var olan dosyayı yeniden üretmez).

Kullanım:
  python g2d_goruntu.py                    # 23 veri seti
  python g2d_goruntu.py --keys iris,wine   # yalnızca bunlar
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import charts
import config
import splits as S
from loaders import prepare
from preprocess import TabularEncoder, encode_global
from registry import BY_KEY

KEYS = ("adult,bcw,car,cmc,credit,dermatology,dry_bean,durum_wheat,early_diabetes,german,heart,human_stress,iris,"
        "libras,mushroom,pistachio,pumpkin,raisin,rice,secom,spambase,wine,yeast")
SIZE = 64


def ciz(Z, variant):
    """render.render_all ile aynı: 256'lık partiler, charts.render_batch."""
    kind, _, color = variant.rpartition("_")
    X = np.concatenate([charts.render_batch(Z[s:s + 256], kind, color, SIZE) for s in range(0, len(Z), 256)], 0)
    assert X.dtype == np.uint8 and X.shape == (len(Z), SIZE, SIZE, 3), (X.dtype, X.shape)
    return X


def yaz(path, X):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, X=X)
    os.replace(tmp, path)


def oku(path):
    with np.load(path) as d:
        return d["X"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=KEYS)
    ap.add_argument("--out", default="g2d_img64")
    a = ap.parse_args()
    out = config.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for key in [k for k in a.keys.split(",") if k]:
        sp = BY_KEY[key]
        payload = S.load_splits(key)
        y = np.asarray(payload["y"])
        prep = prepare(sp)
        assert np.array_equal(y, prep.y), f"{key}: etiketler bölme dosyasıyla uyuşmuyor"
        X = prep.X
        n, d = X.shape
        folds = [f for f in S.iter_folds(payload, "cv") if f[0].startswith("cv-r0-")]
        assert len(folds) == 10, f"{key}: cv-r0 kat sayısı {len(folds)}"
        kd = out / key
        kd.mkdir(parents=True, exist_ok=True)
        Zg = encode_global(X)
        assert Zg.shape == (n, d), f"{key}: genel kodlama boyutu {Zg.shape}"
        nan_genel = int(np.isnan(Zg).sum())          # ana deneydeki görüntülerle aynı kalsın diye değiştirilmez, yalnızca raporlanır
        for v in ("bar_multi",):
            if not (kd / f"{v}.npz").exists():
                yaz(kd / f"{v}.npz", ciz(Zg, v))
        Gm = oku(kd / "bar_multi.npz")
        assert Gm.shape == (n, SIZE, SIZE, 3), f"{key}: {Gm.shape}"
        fark, kirp, deg, nan_say = [], [], [], 0
        for fid, tr, te in folds:
            assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == n
            enc = TabularEncoder().fit(X.iloc[tr])
            ham = (enc._encode(X) - enc.min_) / enc.rng_            # kırpmadan önce
            Zk = enc.transform(X)
            nan_say += int(np.isnan(Zk).sum())
            Zk = np.nan_to_num(Zk, nan=0.0).astype(np.float32)
            assert Zk.shape == (n, d) and Zk.min() >= 0 and Zk.max() <= 1
            p = kd / f"bar_multi__{fid}.npz"
            if not p.exists():
                yaz(p, ciz(Zk, "bar_multi"))
            Xk = oku(p)
            assert Xk.shape == Gm.shape, f"{key} {fid}: {Xk.shape}"
            fark.append(float(np.abs(Zk[te] - Zg[te]).mean()))
            h = ham[te]
            kirp.append(float(((h < 0) | (h > 1)).mean()))
            deg.append(float((Xk[te].reshape(len(te), -1) != Gm[te].reshape(len(te), -1)).any(1).mean()))
        boyut = sum(f.stat().st_size for f in kd.glob("*.npz")) / 1e6
        rows.append(dict(key=key, n=n, d=d, dosya=len(list(kd.glob("*.npz"))), boyut_mb=round(boyut, 2),
                         test_ort_mutlak_fark=round(float(np.mean(fark)), 5), test_kirpilan_oran=round(float(np.mean(kirp)), 5),
                         test_degisen_goruntu_oran=round(float(np.mean(deg)), 4), nan_kat=nan_say, nan_genel=nan_genel))
        r = rows[-1]
        print(f"[tamam] {key}: {n} satır, {d} özellik, {r['dosya']} dosya, {r['boyut_mb']:.1f} MB | test satırlarında: "
              f"ölçek farkı {r['test_ort_mutlak_fark']:.4f}, kırpılan değer %{100 * r['test_kirpilan_oran']:.2f}, "
              f"değişen görüntü %{100 * r['test_degisen_goruntu_oran']:.1f} ({(time.time() - t0) / 60:.1f} dk)", flush=True)
    df = pd.DataFrame(rows)
    ozet = out / "ozet.csv"
    if ozet.exists():
        df = pd.concat([pd.read_csv(ozet), df]).drop_duplicates("key", keep="last")
    df.to_csv(ozet, index=False)
    eksik = [k for k in KEYS.split(",") if len(list((out / k).glob("*.npz"))) != 11]
    print(f"Toplam: {df.dosya.sum()} dosya, {df.boyut_mb.sum():.0f} MB, {(time.time() - t0) / 60:.1f} dk -> {out}")
    if eksik and a.keys == KEYS:
        print("EKSIK:", ",".join(eksik))
        raise SystemExit(1)
    print("SORUN YOK" if not eksik else f"(yalnızca istenen anahtarlar üretildi; 23'ün {23 - len(eksik)}'i hazır)")


if __name__ == "__main__":
    main()
