"""Tüm yöntemlerin ortak kullanacağı bölmeler. Her veri seti için bir kez üretilir, dosyaya kaydedilir."""
import gzip
import json

import numpy as np
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold,
                                     StratifiedShuffleSplit)

import config
from loaders import seed_for


def make_splits(y, key, groups=None):
    y = np.asarray(y)
    n = len(y)
    k = len(np.unique(y))
    if int(np.ceil(n * config.SSS_TEST_SIZE)) < k:
        raise ValueError(f"{key}: test kümesi ({int(np.ceil(n*config.SSS_TEST_SIZE))}) sınıf sayısından ({k}) küçük")
    idx = np.arange(n)
    sss, cv = [], []
    for r in range(config.N_REPEATS_SSS):
        seed = seed_for(key, "sss", r)
        if groups is None:
            tr, te = next(StratifiedShuffleSplit(1, test_size=config.SSS_TEST_SIZE, random_state=seed).split(idx, y))
        else:
            tr, te = next(GroupShuffleSplit(1, test_size=config.SSS_TEST_SIZE, random_state=seed).split(idx, y, groups))
        sss.append({"repeat": r, "seed": seed, "test": np.sort(te).tolist()})
    for r in range(config.N_REPEATS_CV):
        seed = seed_for(key, "cv", r)
        if groups is None:
            it = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=seed).split(idx, y)
        else:
            it = StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=seed).split(idx, y, groups)
        for f, (tr, te) in enumerate(it):
            cv.append({"repeat": r, "fold": f, "seed": seed, "test": np.sort(te).tolist()})
    return {"n": int(n), "sss": sss, "cv": cv}


def save_splits(prep, splits, path=None):
    path = path or (config.SPLITS / f"{prep.key}.json.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": prep.key, "n": splits["n"], "classes": prep.classes, "info": prep.info,
        "config": {"base_seed": config.BASE_SEED, "n_repeats_sss": config.N_REPEATS_SSS,
                   "sss_test_size": config.SSS_TEST_SIZE, "n_folds": config.N_FOLDS,
                   "n_repeats_cv": config.N_REPEATS_CV, "min_class_count": config.MIN_CLASS_COUNT},
        "orig_idx": prep.orig_idx.tolist(), "y": prep.y.tolist(),
        "groups": None if prep.groups is None else prep.groups.tolist(),
        "sss": splits["sss"], "cv": splits["cv"],
    }
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def load_splits(key, path=None):
    path = path or (config.SPLITS / f"{key}.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def iter_folds(payload, kind):
    """kind: 'sss' veya 'cv'. (fold_id, train_idx, test_idx) üretir; indeksler hazırlanmış verideki konumlardır."""
    n = payload["n"]
    all_idx = np.arange(n)
    for i, s in enumerate(payload[kind]):
        te = np.asarray(s["test"])
        mask = np.ones(n, bool)
        mask[te] = False
        yield (f"{kind}-r{s['repeat']}" + (f"-f{s['fold']}" if "fold" in s else ""), all_idx[mask], te)


def inner_splits(y_train, outer_id, n_splits=3, key=""):
    """Eğitim katmanı içinde hiperparametre ayarı için iç CV (aynı dış katman için hep aynı)."""
    y_train = np.asarray(y_train)
    seed = seed_for(key, "inner", outer_id)
    counts = np.bincount(y_train)
    ns = int(max(2, min(n_splits, counts[counts > 0].min())))
    return list(StratifiedKFold(ns, shuffle=True, random_state=seed).split(np.zeros(len(y_train)), y_train))


def verify(payload, groups=None):
    """Bölme bütünlüğü kontrolleri; sorun varsa AssertionError."""
    n = payload["n"]
    y = np.asarray(payload["y"])
    cv = payload["cv"]
    reps = sorted({s["repeat"] for s in cv})
    for r in reps:
        te = np.concatenate([s["test"] for s in cv if s["repeat"] == r])
        assert len(te) == n and len(np.unique(te)) == n, "CV test kümeleri tüm satırları bir kez kapsamalı"
    k = len(np.unique(y))
    min_cls_cv = min(len(np.unique(y[s["test"]])) for s in cv)
    if groups is None:
        assert min_cls_cv == k, "her CV test katmanında tüm sınıflar bulunmalı"
    for s in payload["sss"]:
        assert len(set(s["test"])) == len(s["test"])
    if groups is not None:
        g = np.asarray(groups)
        for s in cv:
            tr = np.setdiff1d(np.arange(n), s["test"])
            assert not (set(g[tr]) & set(g[s["test"]])), "aynı grup hem eğitimde hem testte"
        for s in payload["sss"]:
            tr = np.setdiff1d(np.arange(n), s["test"])
            assert not (set(g[tr]) & set(g[s["test"]])), "SSS: aynı grup hem eğitimde hem testte"
    return {"classes": k, "min_classes_in_cv_test": int(min_cls_cv),
            "min_classes_in_sss_test": int(min(len(np.unique(y[s["test"]])) for s in payload["sss"]))}
