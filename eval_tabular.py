"""Klasik tablo temel yöntemleri: aynı 110 bölme, aynı iç ayırma, aynı ayar bütçesi, aynı ölçüt (log-kayıp).

Yöntemler: lr (lojistik regresyon), rf (rastgele orman), xgb (XGBoost), lgbm (LightGBM), catboost, mlp.
Girdi: görüntü yöntemleriyle aynı kodlama (kategorikler 1..n, medyan/mod doldurma, min-maks), ANCAK burada
ön işleme her eğitim katmanında YALNIZCA eğitim satırlarıyla öğrenilir (TabularEncoder).
Ayar: her (veri seti, yöntem) için sabit bir listeden 8 yapılandırma (tohumlu rastgele örnekleme);
her dış katmanda eğitim içindeki sabit iç ayırmayla (splits.inner_splits, 2/3-1/3) log-kayba göre seçilir,
seçilen yapılandırmayla tüm eğitim satırlarında yeniden eğitilir (7-8 aday, tek iç ayırma).
Çıktı: results/tabular/<anahtar>.csv (yöntem başına bütün bölmeler bitince yazılır; yarıda kalırsa kaldığı yerden devam eder).

Kullanım:
  python eval_tabular.py --keys iris,wine --methods lr,rf --max-splits 6     # duman testi (results/tabular_test)
  python eval_tabular.py --jobs 12                                            # tüm veri setleri, tüm yöntemler
  python eval_tabular.py --wide --methods lr,xgb,lgbm,catboost,mlp --jobs 12 # geniş ayar (24 aday, 3 katlı iç CV, 10 SSS bölmesi)
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score)

import config
import splits as S
from loaders import prepare, seed_for
from preprocess import TabularEncoder
from registry import SPECS, BY_KEY

METHODS = ("lr", "rf", "xgb", "lgbm", "catboost", "mlp")
N_CONFIGS = 8
WIDE_CONFIGS = 24      # --wide: daha geniş ayar (duyarlılık analizi)


def configs(method, key):
    """(veri seti, yöntem) için sabit 8 aday yapılandırma."""
    rng = np.random.default_rng(seed_for(key, "cfg", method))
    ch = lambda xs: xs[int(rng.integers(len(xs)))]
    out = []
    if method == "lr":
        return [{"C": c} for c in np.logspace(-3, 2, N_CONFIGS)]
    for _ in range(N_CONFIGS):
        if method == "rf":
            out.append({"max_features": ch(["sqrt", "log2", 0.5, 1.0]), "min_samples_leaf": ch([1, 2, 5]),
                        "max_depth": ch([None, 8, 16])})
        elif method == "xgb":
            out.append({"learning_rate": ch([0.03, 0.1, 0.3]), "max_depth": ch([3, 5, 7]),
                        "subsample": ch([0.7, 1.0]), "colsample_bytree": ch([0.5, 1.0]), "reg_lambda": ch([1.0, 5.0, 20.0])})
        elif method == "lgbm":
            out.append({"learning_rate": ch([0.03, 0.1, 0.3]), "num_leaves": ch([7, 15, 31]),
                        "min_child_samples": ch([5, 20, 50]), "subsample": ch([0.7, 1.0]), "colsample_bytree": ch([0.5, 1.0])})
        elif method == "catboost":
            out.append({"depth": ch([4, 6]), "learning_rate": ch([0.03, 0.1, 0.3]), "l2_leaf_reg": ch([1.0, 3.0, 10.0])})
        elif method == "mlp":
            out.append({"hidden_layer_sizes": ch([(64,), (128,), (128, 64)]), "alpha": ch([1e-5, 1e-4, 1e-3, 1e-2]),
                        "learning_rate_init": ch([1e-3, 3e-3, 1e-2])})
    return out


def configs_wide(method, key):
    """Geniş ayar: daha zengin arama uzayından 24 aday (tohumlu rastgele)."""
    rng = np.random.default_rng(seed_for(key, "cfgwide", method))
    ch = lambda xs: xs[int(rng.integers(len(xs)))]
    if method == "lr":
        return [{"C": c} for c in np.logspace(-4, 3, WIDE_CONFIGS)]
    out = []
    for _ in range(WIDE_CONFIGS):
        if method == "rf":
            out.append({"max_features": ch(["sqrt", "log2", 0.3, 0.5, 0.8, 1.0]), "min_samples_leaf": ch([1, 2, 3, 5, 10]),
                        "max_depth": ch([None, 6, 10, 16, 24])})
        elif method == "xgb":
            out.append({"learning_rate": ch([0.01, 0.03, 0.05, 0.1, 0.2, 0.3]), "max_depth": ch([2, 3, 4, 5, 6, 8]),
                        "subsample": ch([0.5, 0.7, 0.85, 1.0]), "colsample_bytree": ch([0.3, 0.5, 0.7, 1.0]),
                        "min_child_weight": ch([1, 3, 5, 10]), "reg_lambda": ch([0.1, 1.0, 5.0, 20.0, 50.0])})
        elif method == "lgbm":
            out.append({"learning_rate": ch([0.01, 0.03, 0.05, 0.1, 0.2, 0.3]), "num_leaves": ch([4, 7, 15, 31, 63]),
                        "min_child_samples": ch([3, 5, 10, 20, 50]), "subsample": ch([0.5, 0.7, 0.85, 1.0]),
                        "subsample_freq": 1, "colsample_bytree": ch([0.3, 0.5, 0.7, 1.0]), "reg_lambda": ch([0.0, 1.0, 5.0, 20.0])})
        elif method == "catboost":
            out.append({"depth": ch([3, 4, 5, 6, 8]), "learning_rate": ch([0.02, 0.05, 0.1, 0.2, 0.3]),
                        "l2_leaf_reg": ch([1.0, 3.0, 5.0, 10.0, 30.0])})
        elif method == "mlp":
            out.append({"hidden_layer_sizes": ch([(32,), (64,), (128,), (256,), (64, 32), (128, 64), (256, 128)]),
                        "alpha": ch([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]), "learning_rate_init": ch([3e-4, 1e-3, 3e-3, 1e-2])})
    return out


def make_model(method, cfg, K, seed):
    if method == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=2000))
    if method == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed, **cfg)
    if method == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, tree_method="hist", n_jobs=1, random_state=seed, verbosity=0, **cfg)
    if method == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, n_jobs=1, random_state=seed, verbose=-1, **cfg)
    if method == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=200, thread_count=1, random_seed=seed, verbose=0, allow_writing_files=False, **cfg)
    if method == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), MLPClassifier(max_iter=300, early_stopping=True, n_iter_no_change=15,
                                                              random_state=seed, **cfg))
    raise KeyError(method)


def full_proba(model, Xte, K):
    """Tüm K sınıf sütununu döndürür (eğitimde görünmeyen sınıf için 0)."""
    p = model.predict_proba(Xte)
    cls = np.asarray(getattr(model, "classes_", None) if not hasattr(model, "steps") else model.steps[-1][1].classes_)
    out = np.zeros((len(Xte), K))
    out[:, cls.astype(int)] = p
    return out


def one_fold(key, fid, tr, te, X, y, K, methods, wide=False):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    enc = TabularEncoder().fit(X.iloc[tr])
    Xtr, Xte = enc.transform(X.iloc[tr]), enc.transform(X.iloc[te])
    ytr, yte = y[tr], y[te]
    inner = S.inner_splits(ytr, fid, 3, key)
    inner = inner if wide else inner[:1]            # geniş ayarda 3 katlı iç CV, varsayılanda tek iç ayırma
    cfgs_of = configs_wide if wide else configs
    seed = seed_for(key, "fit", fid)
    rows = []
    for m in methods:
        t0 = time.time()
        best, best_ll = None, np.inf
        for cfg in cfgs_of(m, key):
            try:
                lls = []
                for itr, iva in inner:
                    mod = make_model(m, cfg, K, seed).fit(Xtr[itr], ytr[itr])
                    lls.append(log_loss(ytr[iva], np.clip(full_proba(mod, Xtr[iva], K), 1e-12, 1), labels=list(range(K))))
                ll = float(np.mean(lls))
            except Exception:
                continue
            if ll < best_ll:
                best, best_ll = cfg, ll
        if best is None:
            best = cfgs_of(m, key)[0]
        mod = make_model(m, best, K, seed).fit(Xtr, ytr)
        p = full_proba(mod, Xte, K)
        pred = p.argmax(1)
        try:
            auc = roc_auc_score(yte, p[:, 1]) if K == 2 else roc_auc_score(
                yte, p / np.clip(p.sum(1, keepdims=True), 1e-12, None), multi_class="ovr", average="macro", labels=list(range(K)))
        except ValueError:
            auc = float("nan")
        rows.append({"key": key, "split_id": fid, "protocol": fid.split("-")[0], "method": m, "n_test": len(te),
                     "acc": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
                     "bal_acc": balanced_accuracy_score(yte, pred), "auc": auc,
                     "best_cfg": str(best), "seconds": round(time.time() - t0, 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="")
    ap.add_argument("--protocol", default="full,light")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--wide", action="store_true",
                    help="geniş ayar duyarlılık analizi: 24 aday, 3 katlı iç CV, yalnızca 10 SSS bölmesi -> results/tabular_wide")
    ap.add_argument("--max-splits", type=int, default=0, help="duman testi: her protokolden ilk N bölme (results/tabular_test)")
    a = ap.parse_args()
    out_dir = config.ROOT / "results" / ("tabular_test" if a.max_splits else ("tabular_wide" if a.wide else "tabular"))
    out_dir.mkdir(parents=True, exist_ok=True)
    protos = set(a.protocol.split(","))
    specs = [BY_KEY[k] for k in a.keys.split(",")] if a.keys else [s for s in SPECS if s.protocol in protos]
    methods = [m for m in a.methods.split(",") if m]
    t_all = time.time()
    for sp in specs:
        out = out_dir / f"{sp.key}.csv"
        done = pd.read_csv(out) if out.exists() else pd.DataFrame()
        todo = [m for m in methods if len(done) == 0 or m not in set(done["method"])]
        if not todo:
            print(f"[atla] {sp.key}: hazır")
            continue
        payload = S.load_splits(sp.key)
        prep = prepare(sp)
        y = np.asarray(payload["y"])
        assert np.array_equal(y, prep.y), f"{sp.key}: etiketler bölme dosyasıyla uyuşmuyor"
        K = int(y.max()) + 1
        folds = list(S.iter_folds(payload, "sss")) + list(S.iter_folds(payload, "cv"))
        if a.wide:
            folds = [f for f in folds if f[0].startswith("sss")]
        if a.max_splits:
            folds = [f for f in folds if f[0].startswith("sss")][: a.max_splits] + [f for f in folds if f[0].startswith("cv")][: a.max_splits]
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs)(delayed(one_fold)(sp.key, fid, tr, te, prep.X, y, K, todo, a.wide) for fid, tr, te in folds)
        rows = [r for rr in res for r in rr]
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(out, index=False)
        sub = pd.DataFrame(rows).groupby("method")[["acc", "macro_f1", "auc", "seconds"]].mean()
        print(f"[tamam] {sp.key} ({len(folds)} bölme, {time.time() - t0:.0f} sn)")
        print(sub.round(4).to_string())
    print(f"Toplam: {(time.time() - t_all) / 60:.1f} dk -> {out_dir}")


if __name__ == "__main__":
    main()
