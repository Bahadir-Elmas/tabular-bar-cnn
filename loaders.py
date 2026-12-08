"""Ham veriyi okur, hedefi temizler, nadir sınıfları eler ve gerekirse katmanlı alt örnekler."""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

import config
from registry import Spec


@dataclass
class Prepared:
    key: str
    X: pd.DataFrame            # hazırlanmış satırlar (orijinal sırayla)
    y: np.ndarray              # 0..K-1 etiketler
    classes: List[str]
    orig_idx: np.ndarray       # ham veri içindeki satır konumları
    groups: Optional[np.ndarray]
    info: dict


def seed_for(key: str, *parts) -> int:
    import zlib
    s = f"{key}|{config.BASE_SEED}|" + "|".join(map(str, parts))
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------- ham okuma
def _read_local(spec: Spec):
    def norm(t):
        return "".join(ch for ch in t.lower() if ch.isalnum())

    folder = config.DATA_ROOT / spec.ref
    if not folder.exists():  # kategori alt klasörleri altında olabilir; adlar gevşek eşleştirilir
        want = norm(spec.ref)
        dirs = [p for p in config.DATA_ROOT.rglob("*") if p.is_dir()]
        hits = [p for p in dirs if norm(p.name) == want] or \
               [p for p in dirs if want and (want in norm(p.name) or norm(p.name) in want) and len(norm(p.name)) > 4]
        if not hits:
            raise FileNotFoundError(f"'{spec.ref}' adlı klasör {config.DATA_ROOT} altında bulunamadı. TABIMG_DATA ortam değişkenini kontrol edin.")
        folder = sorted(hits, key=lambda p: len(p.relative_to(config.DATA_ROOT).parts))[0]  # en üstteki eşleşme
    path = folder / spec.file if spec.file else None
    if path is None:
        skip = ("link", "names", "info", "readme", "citation")
        cands = [p for p in folder.rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls", ".data", ".txt")
                 and not any(t in p.name.lower() for t in skip)]
        if len(cands) != 1:
            raise ValueError(f"{spec.key}: 'file' alanını doldurun. Adaylar: {[str(c.relative_to(folder)) for c in cands]}")
        path = cands[0]
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=spec.sep, engine="python")
    tgt = spec.target or df.columns[-1]
    y = df[tgt]
    X = df.drop(columns=[tgt] + list(spec.drop))
    return X, y, None


def _read_uci(spec: Spec):
    cache = config.CACHE / "raw" / f"{spec.key}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    from ucimlrepo import fetch_ucirepo
    try:
        d = fetch_ucirepo(id=int(spec.ref))
        if d.data.features is None:
            raise ValueError("özellik tablosu boş")
    except Exception as e:  # ucimlrepo bazı veri setlerini içe aktarmaya kapatmış olabilir
        print(f"  [{spec.key}] ucimlrepo olmadı ({type(e).__name__}); zip yedek yolu deneniyor")
        out = _read_uci_zip(spec)
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(out, cache)
        return out
    X = d.data.features.copy()
    tdf = d.data.targets
    tgt = spec.target or tdf.columns[0]
    y = tdf[tgt]
    groups = None
    if spec.groups:
        pools = [p for p in (d.data.ids, d.data.original, X) if p is not None]
        for p in pools:
            if spec.groups in p.columns:
                groups = p[spec.groups].copy()
                break
        if groups is None:
            raise KeyError(f"{spec.key}: grup sütunu '{spec.groups}' bulunamadı")
    X = X.drop(columns=[c for c in spec.drop if c in X.columns])
    out = (X, y, groups)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, cache)
    return out


_ZIP_URLS = {
    "secom": ["https://archive.ics.uci.edu/static/public/179/secom.zip"],
    "libras": ["https://archive.ics.uci.edu/static/public/181/libras+movement.zip",
               "https://archive.ics.uci.edu/static/public/181/libras%2Bmovement.zip"],
}


def _find_local(fname: str):
    """DATA_ROOT altında (zip'ten çıkarılmış) dosyayı arar; en üstteki eşleşmeyi döndürür."""
    hits = [p for p in config.DATA_ROOT.rglob("*") if p.is_file() and p.name.lower() == fname.lower()]
    return sorted(hits, key=lambda p: len(p.parts))[0] if hits else None


def _parse_secom(data, labels):
    X = pd.read_csv(data, sep=r"\s+", header=None)
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    y = pd.read_csv(labels, sep=r"\s+", header=None).iloc[:, 0]
    keep = [c for c in X.columns if X[c].nunique(dropna=True) > 1]   # sabit/boş sütunları at
    return X[keep], y, None


def _parse_libras(data):
    df = pd.read_csv(data, header=None)
    X = df.iloc[:, :-1].copy()
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    return X, df.iloc[:, -1], None


def _read_uci_zip(spec: Spec):
    """Önce DATA_ROOT altındaki çıkarılmış dosyalar, sonra _manuel/<key>.zip, sonra UCI'den indirme."""
    import io, zipfile, urllib.request
    if spec.key == "secom":
        d, l = _find_local("secom.data"), _find_local("secom_labels.data")
        if d and l:
            return _parse_secom(d, l)
    if spec.key == "libras":
        d = _find_local("movement_libras.data")
        if d:
            return _parse_libras(d)
    manual = config.DATA_ROOT / "_manuel" / f"{spec.key}.zip"
    blob = None
    if manual.exists():
        blob = manual.read_bytes()
    else:
        last = None
        for url in _ZIP_URLS.get(spec.key, []):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    blob = r.read()
                break
            except Exception as e:
                last = e
        if blob is None:
            raise RuntimeError(f"{spec.key}: dosya bulunamadı. {config.DATA_ROOT} altına çıkarılmış dosyaları koyun ({last})")
    zf = zipfile.ZipFile(io.BytesIO(blob))
    names = {n.lower(): n for n in zf.namelist()}
    if spec.key == "secom":
        return _parse_secom(zf.open(names["secom.data"]), zf.open(names["secom_labels.data"]))
    return _parse_libras(zf.open(names["movement_libras.data"]))


def _read_openml(spec: Spec):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=int(spec.ref), as_frame=True, parser="auto", data_home=str(config.CACHE / "openml"))
    X = d.data.copy()
    y = d.target
    X = X.drop(columns=[c for c in spec.drop if c in X.columns])
    return X, y, None


def _read_sklearn(spec: Spec):
    from sklearn import datasets as ds
    d = getattr(ds, f"load_{spec.ref}")(as_frame=True)
    return d.data, d.target, None


def load_raw(spec: Spec):
    fn = {"local": _read_local, "uci": _read_uci, "openml": _read_openml, "sklearn": _read_sklearn}[spec.source]
    X, y, groups = fn(spec)
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    if groups is not None:
        groups = pd.Series(groups).reset_index(drop=True)
    return X, y, groups


# ----------------------------------------------------------------- hedef temizleme
def clean_target(y: pd.Series, bins=None) -> pd.Series:
    if bins:
        yn = pd.to_numeric(y, errors="coerce")
        labels = [f"c{i}" for i in range(len(bins) + 1)]
        return pd.cut(yn, [-np.inf] + list(bins) + [np.inf], labels=labels).astype(object).where(yn.notna())
    if pd.api.types.is_numeric_dtype(y):
        yn = y.astype(float)
        if (yn.dropna() % 1 == 0).all():
            return yn.astype("Int64").astype(str).where(yn.notna())
        return yn.astype(str).where(yn.notna())
    s = y.astype(str).str.strip().str.rstrip(".")
    return s.where(y.notna() & (s != "") & (s.str.lower() != "nan"))


def stratified_cap(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """cap satırı katmanlı seçer; her sınıfa en az min(sayı, CAP_CLASS_FLOOR) örnek ayırır."""
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    floor = np.minimum(counts, config.CAP_CLASS_FLOOR)
    remaining = cap - floor.sum()
    if remaining < 0:   # çok sınıflı ve küçük cap: tabanı küçült
        floor = np.maximum(1, (floor * cap / floor.sum()).astype(int))
        remaining = cap - floor.sum()
    spare = counts - floor
    quota = floor + np.floor(remaining * spare / max(spare.sum(), 1)).astype(int)
    quota = np.minimum(quota, counts)
    # yuvarlama artığını en büyük sınıflara dağıt
    left = cap - quota.sum()
    order = np.argsort(-(counts - quota))
    i = 0
    while left > 0 and (counts - quota).sum() > 0:
        c = order[i % len(order)]
        if quota[c] < counts[c]:
            quota[c] += 1
            left -= 1
        i += 1
    picked = []
    for c, q in zip(classes, quota):
        idx = np.flatnonzero(y == c)
        picked.append(rng.choice(idx, size=q, replace=False))
    return np.sort(np.concatenate(picked))


def _imb(y):
    c = np.bincount(y)
    return float(c.max() / c.min())


def prepare(spec: Spec) -> Prepared:
    X, y, groups = load_raw(spec)
    n_raw = len(X)
    yc = clean_target(y, spec.target_bins)
    keep = yc.notna().to_numpy().copy()
    info = {"n_raw": int(n_raw), "n_missing_target": int((~keep).sum())}

    cnt = yc[keep].value_counts()
    rare = sorted(cnt[cnt < config.MIN_CLASS_COUNT].index.tolist())
    keep = keep & ~yc.isin(rare).to_numpy()
    info["dropped_classes"] = [f"{r} (n={int(cnt[r])})" for r in rare]

    idx = np.flatnonzero(keep)
    classes = sorted(yc.iloc[idx].unique().tolist())
    cmap = {c: i for i, c in enumerate(classes)}
    ycode = yc.iloc[idx].map(cmap).values.astype(np.int64)
    info["n_after_class_filter"] = int(len(idx))
    info["imbalance_before_cap"] = round(_imb(ycode), 2)

    cap = spec.cap
    info["cap"] = cap
    if cap and len(idx) > cap:
        sel = stratified_cap(ycode, cap, seed_for(spec.key, "cap"))
        idx, ycode = idx[sel], ycode[sel]
        info["cap_applied"] = True
    else:
        info["cap_applied"] = False
    info["n_final"] = int(len(idx))
    info["n_classes"] = len(classes)
    info["n_features"] = int(X.shape[1])
    info["imbalance_final"] = round(_imb(ycode), 2)

    g = None
    if groups is not None:
        gg = groups.iloc[idx].astype(str)
        if spec.key == "mice":
            gg = gg.str.split("_").str[0]
        g = pd.factorize(gg)[0]
        info["n_groups"] = int(len(np.unique(g)))
    Xp = X.iloc[idx].reset_index(drop=True)
    return Prepared(spec.key, Xp, ycode, [str(c) for c in classes], idx, g, info)
