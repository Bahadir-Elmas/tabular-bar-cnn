"""TabPFN karşılaştırması: aynı 10 dış kat (cv-r0), klasik tablo yöntemleriyle aynı girdi kodlaması,
VARSAYILAN ayarlar (ayar araması yok, test verisine hiç bakılmaz; sızıntı yok).

Ayrı 'tabpfn' ortamında çalışır (tabimg ortamına dokunmaz). Girdi: tabpfn_hazirla.py'nin ürettiği tabpfn_girdi/*.npz.
Sürümler (tabpfn paketindeki ModelVersion adlarıyla):
  v2    Nature 2025 modeli (Hollmann ve ark.). Lisans: Prior Labs License (Apache 2.0 + atıf). Giriş gerekmez.
        Sınırlar: 10.000 eğitim satırı, 500 özellik, 10 sınıf. Sınırı aşan veri setlerinde (Dry bean, SECOM)
        ignore_pretraining_limits=True kullanılır ve 'not' sütununa yazılır. 10'dan çok sınıfta (Libras)
        tabpfn-extensions'ın ManyClassClassifier sarmalayıcısı kullanılır (kurulu değilse o veri seti atlanır).
  v3.5  Paketin güncel varsayılan modeli. Ticari olmayan lisans: ilk kullanımda tarayıcı açılır, PriorLabs hesabıyla
        giriş yapılıp lisans kabul edilir (bir kez).
Çıktı: results/tabpfn/<anahtar>.csv (eval_tabular.py ile aynı sütunlar; method = tabpfn_v2, tabpfn_v3.5)
       results/tabpfn/probs/<anahtar>/<kat>__tabpfn_<sürüm>.npy, <kat>__test_idx.npy, y.npy
Her kat bitince kaydedilir; yarıda kalırsa aynı komutla kaldığı yerden devam eder.

Kullanım:
  python eval_tabpfn.py --deneme                  # iris, wine, libras; ilk 2 kat; v2 (results/tabpfn_deneme)
  python eval_tabpfn.py --deneme --surum v3.5     # v3.5 için giriş ve deneme
  python eval_tabpfn.py --surum v2                # 23 veri seti
  python eval_tabpfn.py --surum v3.5
  python eval_tabpfn.py --kontrol --surum v2,v3.5 # eksik kat var mı
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
GIRDI = ROOT / "tabpfn_girdi"
SINIR = {"v2": (10_000, 500), "v2.5": (50_000, 2000), "v2.6": (50_000, 2000)}   # (eğitim satırı, özellik)
ON_SINIF = {"v2", "v2.5", "v2.6"}                                                # en çok 10 sınıf
DENEME_KEYS = ["iris", "wine", "libras"]


class EklentiYok(Exception):
    pass


def atomik_csv(df, path):
    tmp = path.with_name(path.name + ".yarim")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomik_npy(arr, path):
    tmp = path.with_name(path.stem + ".yarim.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def many_class(est, seed):
    try:
        from tabpfn_extensions.many_class import ManyClassClassifier
    except ImportError as e:
        raise EklentiYok("10'dan çok sınıf için tabpfn-extensions[many_class] gerekli") from e
    return ManyClassClassifier(estimator=est, random_state=seed)


def model_kur(surum, cat, seed, n_tr, d, K, cihaz, bellek_tasarruf=False):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    notlar = []
    kw = dict(device=cihaz, random_state=seed, categorical_features_indices=[int(c) for c in cat] or None)
    s = SINIR.get(surum)
    if s and (n_tr > s[0] or d > s[1]):
        kw["ignore_pretraining_limits"] = True
        notlar.append("sinir_asildi")
    if bellek_tasarruf:
        kw["memory_saving_mode"] = True
        notlar.append("bellek_tasarruf")
    clf = TabPFNClassifier.create_default_for_version(ModelVersion(surum), **kw)
    if K > 10 and surum in ON_SINIF:
        clf = many_class(clf, seed)
        notlar.append("many_class")
    return clf, notlar


def tek_kat(Z, fid, y, K, cat, surum, cihaz):
    import torch
    Xtr, Xte = Z[f"{fid}__Xtr"], Z[f"{fid}__Xte"]
    tr, te = Z[f"{fid}__tr"], Z[f"{fid}__te"]
    seed = int(Z[f"{fid}__seed"]) % (2 ** 31 - 1)
    for deneme in (0, 1):
        clf, notlar = model_kur(surum, cat, seed, len(tr), Xtr.shape[1], K, cihaz, bellek_tasarruf=deneme == 1)
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Xtr, y[tr])
                P = clf.predict_proba(Xte)
            break
        except torch.cuda.OutOfMemoryError:
            del clf
            torch.cuda.empty_cache()
            if deneme == 1:
                raise
            print(f"  [bellek yetmedi] {fid}: bellek tasarruf moduyla yeniden deneniyor", flush=True)
    sn = time.time() - t0
    p = np.zeros((len(te), K))
    p[:, np.asarray(clf.classes_).astype(int)] = P
    del clf
    if cihaz == "cuda":
        torch.cuda.empty_cache()
    return te, p, sn, notlar


def kontrol(out, surumler):
    keys = sorted(f.stem for f in GIRDI.glob("*.npz") if not f.stem.endswith(".yarim"))
    sorun, ort = 0, {s: [] for s in surumler}
    for key in keys:
        csv = out / f"{key}.csv"
        d = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=["method", "split_id", "macro_f1"])
        satir = [f"{key:16s}"]
        for s in surumler:
            m = f"tabpfn_{s}"
            g = d[(d.method == m) & d.split_id.astype(str).str.startswith("cv-r0-")]
            eksik_p = sum(not (out / "probs" / key / f"{fid}__{m}.npy").exists() for fid in g.split_id)
            ok = len(g) == 10 and eksik_p == 0
            sorun += 0 if ok else 1
            if len(g):
                ort[s].append(g.macro_f1.mean())
            satir.append(f"{s}: {len(g):2d}/10 kat" + ("" if ok else "  EKSİK") + (f"  f1={g.macro_f1.mean():.4f}" if len(g) else ""))
        print("  ".join(satir))
    for s in surumler:
        if ort[s]:
            print(f"Ortalama makro-F1 ({s}, {len(ort[s])} veri seti): {100 * np.mean(ort[s]):.2f}")
    print("SORUN YOK" if sorun == 0 else f"EKSİK: {sorun} (veri seti x sürüm)")
    return sorun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surum", default="v2", help="virgülle: v2, v2.5, v2.6, v3, v3.5")
    ap.add_argument("--keys", default="")
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--kontrol", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="yalnızca deneme için; büyük veride çalışmaz")
    a = ap.parse_args()
    surumler = [s.strip() for s in a.surum.split(",") if s.strip()]
    out = ROOT / "results" / ("tabpfn_deneme" if a.deneme else "tabpfn")
    out.mkdir(parents=True, exist_ok=True)
    if not GIRDI.exists() or not any(GIRDI.glob("*.npz")):
        print("tabpfn_girdi klasörü yok ya da boş: önce tabimg ortamında run_tabpfn_hazirla.bat çalıştırın.")
        sys.exit(2)
    if a.kontrol:
        sys.exit(0 if kontrol(out, surumler) == 0 else 1)

    import torch
    import tabpfn
    if not a.cpu and not torch.cuda.is_available():
        print("GPU görünmüyor (torch.cuda.is_available() = False). Doğru ortam mı? (conda activate tabpfn) "
              "PyTorch CUDA sürümüyle mi kuruldu?")
        sys.exit(2)
    cihaz = "cpu" if a.cpu else "cuda"
    gpu = torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu"
    print(f"tabpfn {tabpfn.__version__} | torch {torch.__version__} | cihaz: {gpu}", flush=True)
    (out / f"ortam_{'_'.join(surumler)}.json").write_text(json.dumps({"tabpfn": tabpfn.__version__, "torch": torch.__version__, "cihaz": gpu,
                                                "surumler": surumler}, ensure_ascii=False))
    if a.deneme:
        keys = DENEME_KEYS
    elif a.keys:
        keys = [k for k in a.keys.split(",") if k]
    else:
        keys = sorted(f.stem for f in GIRDI.glob("*.npz") if not f.stem.endswith(".yarim"))
    t_all = time.time()
    for surum in surumler:
        m = f"tabpfn_{surum}"
        print(f"=== {m}: {len(keys)} veri seti ===", flush=True)
        for key in keys:
            Z = np.load(GIRDI / f"{key}.npz")
            y, K, cat = Z["y"], int(Z["K"]), Z["cat"]
            fids = [str(f) for f in Z["fids"]][: 2 if a.deneme else None]
            csv = out / f"{key}.csv"
            done = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
            bitmis = set(zip(done.split_id, done.method)) if len(done) else set()
            pdir = out / "probs" / key
            pdir.mkdir(parents=True, exist_ok=True)
            if not (pdir / "y.npy").exists():
                atomik_npy(y, pdir / "y.npy")
            for fid in fids:
                if (fid, m) in bitmis:
                    continue
                try:
                    te, p, sn, notlar = tek_kat(Z, fid, y, K, cat, surum, cihaz)
                except EklentiYok as e:
                    print(f"[atla] {key} {m}: {e}", flush=True)
                    break
                yte, pred = y[te], p.argmax(1)
                try:
                    auc = roc_auc_score(yte, p[:, 1]) if K == 2 else roc_auc_score(
                        yte, p / np.clip(p.sum(1, keepdims=True), 1e-12, None), multi_class="ovr", average="macro",
                        labels=list(range(K)))
                except ValueError:
                    auc = float("nan")
                row = {"key": key, "split_id": fid, "protocol": "cv", "method": m, "n_test": len(te),
                       "acc": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
                       "bal_acc": balanced_accuracy_score(yte, pred), "auc": auc,
                       "best_cfg": "varsayilan", "seconds": round(sn, 2), "not": ",".join(notlar)}
                atomik_npy(te, pdir / f"{fid}__test_idx.npy")
                atomik_npy(p.astype(np.float32), pdir / f"{fid}__{m}.npy")
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                atomik_csv(done, csv)
                ek = f" [{','.join(notlar)}]" if notlar else ""
                print(f"[tamam] {key} {m} {fid}: f1={row['macro_f1']:.4f} ({sn:.0f} sn){ek}", flush=True)
            g = done[done.method == m] if len(done) else done
            if len(g):
                print(f"  {key} {m}: {len(g)} kat, ort. makro-F1 = {g.macro_f1.mean():.4f}", flush=True)
    print(f"Toplam: {(time.time() - t_all) / 60:.1f} dk -> {out}", flush=True)
    print("HEPSI TAMAM", flush=True)


if __name__ == "__main__":
    main()
