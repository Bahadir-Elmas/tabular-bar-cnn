"""Mimari araması, daha sağlam seçim ve daha çok test örneğiyle (sızıntısız).

Fark (arch_search.py'ye göre):
  1) DIŞ DEĞERLENDİRME: 5 rastgele bölme yerine 10 katlı çapraz doğrulama (cv-r0-f0 ... f9).
     Her örnek tam bir kez test edilir; test kümesi hiçbir seçimde kullanılmaz.
  2) SEÇİM: Her dış katın EĞİTİM kısmı 3 iç parçaya bölünür (splits.inner_splits). Her yapılandırma 3 kez eğitilir;
     her seferinde bir iç parça doğrulama (erken durdurma + kayıp ölçümü) olarak kullanılır.
     Yapılandırmanın puanı = 3 iç doğrulama kaybının ortalaması -> seçim eğitim verisinin TAMAMINA dayanır.
  3) TAHMİN: Bir yapılandırmanın dış test tahmini = 3 iç modelin olasılıklarının ortalaması.
     Her (kat, yapılandırma) için test olasılıkları kaydedilir; analizde
       - en düşük ortalama iç kayıplı tek yapılandırma,
       - en düşük kayıplı 3 / 5 yapılandırmanın ortalaması
     hesaplanır. Hepsi yalnızca iç doğrulama kaybına bakılarak seçilir.

Kullanım:
  python arch_cv.py --keys libras,wine,heart,iris,dermatology,german
Çıktı: results/<out>/<key>.csv (satır = kat x yapılandırma) ve results/<out>/probs/<key>/<kat>__<cfg>.npy
Yarıda kalırsa aynı komut kaldığı yerden devam eder.

Küme (TRUBA) eklentileri. Yeni seçenekler verilmezse davranış öncekiyle AYNIDIR.
  --sure-siniri SN : program kendi süresini ölçer; sıradaki (kat, yapılandırma) birimi süreye sığmayacaksa
                     her şeyi kaydedip 3 koduyla çıkar (zincir betiği işi yeniden kuyruğa koyar). 0: sınır yok.
  --folds 0-4      : yalnızca bu dış katlar (aralık "0-4" ya da "0+3+7"; virgül YOK, sbatch ile sorun çıkmasın).
  --img-dir DIZIN  : görüntüler çizilmez, DIZIN/<key>/<variant>.npz dosyasından okunur (X: uint8 [n,S,S,3]).
                     Rakip yöntemlerin 64x64 görüntüleri için (rivals.py --img64 çıktısı: rival_img64).
                     Dosya yoksa (yöntem o veri setinde uygulanamamışsa) veri seti atlanır.
  --list-file DOSYA: --keys yerine anahtarları dosyadan okur (satır başına ya da virgülle).
  Yazmalar atomiktir (önce geçici dosya, sonra yer değiştirme): iş kesilse bile yarım dosya kalmaz.

--olcek seçeneği (5 Aralık). Seçenek verilmezse davranış öncekiyle AYNIDIR.
  --olcek kat      : kat bazlı ölçekleme duyarlılık analizi. Görüntüler her dış kat için ayrı okunur:
                     DIZIN/<key>/<variant>__<kat>.npz  (ör. bar_multi__cv-r0-f3.npz). Bu dosyalarda min-maks ölçekleme,
                     medyan/mod doldurma ve kategori kodları YALNIZCA o katın eğitim satırlarından öğrenilmiştir
                     (g2d_goruntu.py üretir). --img-dir zorunludur. Tohumlar, bölmeler ve ağlar değişmez.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import config
import splits as S
from arch_search import GRID, cfg_name, train_cfg
from render import render_all
from loaders import prepare, seed_for
from preprocess import encode_global
from registry import BY_KEY
from scratch_cnn import metrics

SURE_DOLDU = 3          # zincir betiğine "devam gerekiyor" diyen çıkış kodu


def parse_folds(s):
    if not s:
        return None
    if "-" in s:
        a, b = s.split("-")
        return set(range(int(a), int(b) + 1))
    return {int(t) for t in s.split("+")}


def csv_yaz_atomik(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def npy_yaz_atomik(path, arr):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def goruntuleri_oku(img_dir, key, variant, n, size, ek=""):
    """rivals.py --img64 çıktısını okur: uint8 [n,S,S,3] -> torch uint8 [n,3,S,S]."""
    import torch
    path = os.path.join(img_dir, key, f"{variant}{ek}.npz")
    with np.load(path) as d:
        X = d["X"]
    assert X.ndim == 4 and X.shape[0] == n, f"{path}: satır sayısı {X.shape[0]} != bölme dosyasındaki {n}"
    assert X.shape[1] == X.shape[2] == size and X.shape[3] == 3, f"{path}: boyut {X.shape} beklenen [n,{size},{size},3]"
    return torch.from_numpy(np.ascontiguousarray(X.astype(np.uint8))).permute(0, 3, 1, 2).contiguous()


def main():
    t_basla = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="")
    ap.add_argument("--list-file", default="", help="anahtar listesi dosyası (--keys yerine)")
    ap.add_argument("--variant", default="bar_multi")
    ap.add_argument("--repeat", type=int, default=0, help="kullanılacak 10 katlı CV tekrarı (varsayılan r0)")
    ap.add_argument("--folds", default="", help='yalnızca bu dış katlar: "0-4" ya da "0+3+7" (boş: hepsi)')
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="archcv")
    ap.add_argument("--img-dir", default="", help="görüntüleri bu dizindeki <key>/<variant>.npz dosyalarından oku")
    ap.add_argument("--sure-siniri", type=float, default=0, help="saniye; 0: sınır yok")
    ap.add_argument("--olcek", default="tum", choices=["tum", "kat"],
                    help="tum: görüntüler bütün katlarda aynı (varsayılan); kat: her dış kat için ayrı görüntü dosyası")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.list_file:
        with open(a.list_file, encoding="utf-8") as f:
            keys = [k.strip() for k in f.read().replace(",", "\n").split() if k.strip()]
    else:
        keys = [k for k in a.keys.split(",") if k]
    if not keys:
        ap.error("--keys ya da --list-file gerekli")
    if a.olcek == "kat" and not a.img_dir:
        ap.error("--olcek kat için --img-dir gerekli")
    fold_set = parse_folds(a.folds)
    import torch
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    print(f"cihaz: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)
    out_dir = config.ROOT / "results" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    en_uzun = 0.0                                    # şimdiye kadarki en uzun birim (sn)

    def sure_kontrol():
        if a.sure_siniri and time.time() - t_basla + 1.25 * en_uzun > a.sure_siniri:
            print(f"Süre doluyor ({(time.time() - t_basla) / 60:.0f} dk geçti); her şey kaydedildi, "
                  f"kaldığı yerden devam edecek.", flush=True)
            sys.exit(SURE_DOLDU)

    for key in keys:
        sp = BY_KEY[key]
        payload = S.load_splits(key)
        y = np.asarray(payload["y"])
        K = int(y.max()) + 1
        folds = [f for f in S.iter_folds(payload, "cv") if f[0].startswith(f"cv-r{a.repeat}-")]
        if fold_set is not None:
            folds = [f for f in folds if int(f[0].rsplit("-f", 1)[1]) in fold_set]
        out = out_dir / f"{key}.csv"
        pdir = out_dir / "probs" / key
        pdir.mkdir(parents=True, exist_ok=True)
        done = pd.read_csv(out) if out.exists() else pd.DataFrame()
        ds = set(zip(done["cfg"], done["split_id"])) if len(done) else set()
        if all((cfg_name(c), f[0]) in ds for c in GRID for f in folds):
            print(f"[atla] {key}: hepsi hazır", flush=True)
            continue
        sure_kontrol()
        kat_modu = a.olcek == "kat"
        if kat_modu:
            eksik = [f[0] for f in folds if not os.path.exists(os.path.join(a.img_dir, key, f"{a.variant}__{f[0]}.npz"))]
            if eksik:
                print(f"HATA: {key}: kat görüntüsü eksik ({len(eksik)} kat; ilki {a.variant}__{eksik[0]}.npz)", flush=True)
                sys.exit(2)
            imgs = None
            print(f"[veri] {key}: {len(y)} satır, {K} sınıf, {len(folds)} kat, kat bazlı ölçekleme (görüntü her kat için ayrı "
                  f"okunur) ({(time.time() - t_basla) / 60:.1f} dk)", flush=True)
        else:
            if a.img_dir and not os.path.exists(os.path.join(a.img_dir, key, f"{a.variant}.npz")):
                print(f"[uygulanamaz] {key} {a.variant}: görüntü dosyası yok (ör. SuperTML, d > 100); atlandı", flush=True)
                continue
            if a.img_dir:
                imgs = goruntuleri_oku(a.img_dir, key, a.variant, len(y), a.size)
            else:
                Z = encode_global(prepare(sp).X)
                imgs = render_all(Z, a.variant, a.size)
            assert imgs.shape[0] == len(y), f"{key}: görüntü sayısı {imgs.shape[0]} != etiket sayısı {len(y)}"
            try:
                imgs = imgs.to(dev)
            except RuntimeError:
                pass
            print(f"[veri] {key}: {len(y)} satır, {K} sınıf, {len(folds)} kat, görüntü {tuple(imgs.shape)} "
                  f"({(time.time() - t_basla) / 60:.1f} dk)", flush=True)
        for fid, tr, te in folds:
            ti = pdir / f"{fid}__test_idx.npy"
            if not ti.exists():
                npy_yaz_atomik(ti, te)
            if kat_modu:
                if all((cfg_name(c), fid) in ds for c in GRID):
                    continue
                sure_kontrol()
                imgs = goruntuleri_oku(a.img_dir, key, a.variant, len(y), a.size, ek=f"__{fid}")
                try:
                    imgs = imgs.to(dev)
                except RuntimeError:
                    pass
            inner = S.inner_splits(y[tr], fid, a.inner, key)
            for c in GRID:
                nm = cfg_name(c)
                if (nm, fid) in ds:
                    continue
                sure_kontrol()
                t1 = time.time()
                P, vls, eps = [], [], []
                for j, (ia, ib) in enumerate(inner):
                    seed = (seed_for(key, "archcv", fid, j) + c["d"] * 100 + c["w"] + c["k"] * 7) % (2 ** 31)
                    p, vl, ep = train_cfg(imgs, y, tr[ia], tr[ib], te, c, K, dev, a.epochs, a.batch, a.lr, seed, a.patience)
                    P.append(p); vls.append(vl); eps.append(ep)
                Pm = np.mean(P, 0)
                npy_yaz_atomik(pdir / f"{fid}__{nm}.npy", Pm.astype(np.float32))
                row = {"split_id": fid, "n_test": len(te), **metrics(y[te], Pm, K), "key": key, "variant": a.variant,
                       "cfg": nm, **{f"c_{k}": v for k, v in c.items()}, "val_ce": float(np.mean(vls)),
                       "val_ce_sd": float(np.std(vls)), "epochs": float(np.mean(eps)), "inner": len(inner),
                       "size": a.size, "seconds": round(time.time() - t1, 1), **({"olcek": "kat"} if kat_modu else {})}
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                csv_yaz_atomik(done, out)
                ds.add((nm, fid))
                en_uzun = max(en_uzun, time.time() - t1)
                print(f"[tamam] {key} {nm} {fid}: ic_kayip={row['val_ce']:.3f} f1={row['macro_f1']:.4f} "
                      f"({row['seconds']:.0f} sn)", flush=True)
            if kat_modu:
                imgs = None
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        del imgs
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Toplam: {(time.time() - t_basla) / 60:.1f} dk -> {out_dir}", flush=True)
    print("HEPSI TAMAM", flush=True)


if __name__ == "__main__":
    main()
