import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import splits as S
from loaders import prepare, stratified_cap
from preprocess import TabularEncoder
from registry import Spec


def sk(key, ref, cap=None):
    return Spec(key, key, "sklearn", ref, "new", "full", cap)


@pytest.fixture(autouse=True)
def tmp_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLITS", tmp_path)


@pytest.mark.parametrize("ref", ["iris", "wine", "breast_cancer"])
def test_basic_properties(ref):
    prep = prepare(sk(ref, ref))
    sp = S.make_splits(prep.y, ref)
    S.save_splits(prep, sp)
    pl = S.load_splits(ref)
    info = S.verify(pl)
    assert info["min_classes_in_cv_test"] == len(prep.classes)
    assert len(pl["cv"]) == config.N_FOLDS * config.N_REPEATS_CV
    assert len(pl["sss"]) == config.N_REPEATS_SSS
    for fid, tr, te in S.iter_folds(pl, "cv"):
        assert not set(tr) & set(te) and len(tr) + len(te) == pl["n"]


def test_deterministic():
    prep = prepare(sk("iris", "iris"))
    a, b = S.make_splits(prep.y, "iris"), S.make_splits(prep.y, "iris")
    assert a == b
    c = S.make_splits(prep.y, "wine")   # farklı anahtar -> farklı bölme
    assert a["cv"][0]["test"] != c["cv"][0]["test"]


def test_cap_keeps_all_classes_and_floor():
    rng = np.random.RandomState(0)
    y = np.concatenate([np.zeros(9000), np.ones(500), np.full(40, 2), np.full(12, 3)]).astype(int)
    rng.shuffle(y)
    sel = stratified_cap(y, 1000, 1)
    assert len(sel) == 1000 and len(np.unique(sel)) == 1000
    cnt = np.bincount(y[sel])
    assert cnt[3] == 12 and cnt[2] >= 20 and (cnt > 0).all()


def test_rare_class_dropped():
    class Fake(Spec): ...
    import loaders
    X = pd.DataFrame({"a": np.arange(100.0)})
    y = pd.Series(["a"] * 60 + ["b"] * 35 + ["c"] * 5)
    orig = loaders.load_raw
    loaders.load_raw = lambda spec: (X, y, None)
    try:
        prep = prepare(Spec("t", "t", "sklearn", "iris", "new", "full", None))
    finally:
        loaders.load_raw = orig
    assert prep.classes == ["a", "b"] and len(prep.y) == 95
    assert prep.info["dropped_classes"] == ["c (n=5)"]
    assert (prep.orig_idx < 95).all()


def test_group_split_no_leak():
    rng = np.random.RandomState(3)
    g = np.repeat(np.arange(120), 3)
    y = np.repeat(rng.randint(0, 2, 120), 3)
    sp = S.make_splits(y, "grp", g)
    pl = {"n": len(y), "y": y.tolist(), **sp}
    S.verify(pl, g)


def test_encoder_no_leakage_and_range():
    Xtr = pd.DataFrame({"c": ["x", "y", "x", None], "n": [1.0, 3.0, np.nan, 5.0]})
    Xte = pd.DataFrame({"c": ["z", "y"], "n": [100.0, -9.0]})
    enc = TabularEncoder().fit(Xtr)
    Ztr, Zte = enc.transform(Xtr), enc.transform(Xte)
    assert Ztr.min() >= 0 and Ztr.max() <= 1 and Zte.min() >= 0 and Zte.max() <= 1
    assert enc.min_[1] == 1.0 and enc.rng_[1] == 4.0   # aralık yalnızca eğitimden
    assert Zte[0, 0] == 0.0                            # görülmeyen kategori -> 0 (kırpıldıktan sonra)


def test_inner_splits_stable():
    y = np.repeat([0, 1, 2], 20)
    a, b = S.inner_splits(y, "cv-r0-f0", key="iris"), S.inner_splits(y, "cv-r0-f0", key="iris")
    assert all((x[1] == z[1]).all() for x, z in zip(a, b))
