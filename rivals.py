"""Rakip tablo-görüntü kodlamaları (makale, Bölüm III-G): TINTO, IGTD, SuperTML, BarGraph, DeepInsight.
Görüntüler TINTOlib 1.4.0 ile üretilir ve 64x64'e getirilerek rival_img64/<anahtar>/<ayar>.npz (X: uint8 [n,64,64,3])
olarak kaydedilir. Bu dosyalar arch_cv.py --img-dir rival_img64 --variant <ayar> ile sıfırdan eğitilen ESA'ya verilir.

Makaledeki temel ayarlar (varsayılan --methods):
  tinto        TINTO, PCA, 20x20, bulanıklaştırma var
  igtd         IGTD, ızgara ceil(sqrt(d))^2
  supertml     SuperTML-EF, yazı boyu ızgara hücresine göre, 224x224 (d > 100 ise uygulanmaz)
  bargraph     BarGraph, sütun 3 px, boşluk 1 px (d > 100 ise 1/0)
  deepinsight  DeepInsight, PCA, 50x50
Girdi: ana deneylerdeki özellik matrisi (loaders.prepare + preprocess.encode_global; etiketsiz, 0-1 ölçekli).
Yerleşimler (TINTO/DeepInsight piksel konumları, IGTD özellik-piksel eşlemesi) tüm satırlardan bir kez öğrenilir;
etiket kullanan seçenekler (SuperTML özellik önemi, DeepInsight 'relevance') kullanılmaz.
Küçültmede ızgara tipi yöntemler (IGTD, BarGraph, DeepInsight) için alan ortalaması (BOX), büyütmede en yakın komşu;
TINTO ve SuperTML için bikübik.

Not: Bu dosya, çalışmada kullanılan rivals.py'nin kırpılmış sürümüdür. Görüntü üretim kodu aynıdır; özgün dosya aynı
geçişte önceden eğitilmiş omurgalardan özellik de çıkarıyordu (bu makalede kullanılmaz) ve o kısım çıkarıldı.

Kullanım:
  python rivals.py --selftest
  python rivals.py --keys wine,iris          # küçük deneme
  python rivals.py                           # 23 veri seti, 5 temel ayar
"""
import argparse
import math
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageFont

import config
from loaders import prepare
from preprocess import encode_global
from registry import SPECS, BY_KEY

warnings.filterwarnings("ignore")

ALL_METHODS = ("tinto,tinto_nb,tinto_p40,igtd,igtd_big,supertml,supertml_big,"
               "bargraph,bargraph_w1,bargraph_w5,deepinsight,deepinsight_kpca")
BASE_METHODS = "tinto,igtd,supertml,bargraph,deepinsight"     # makaledeki temel ayarlar

# SuperTML kütüphanesi "arial.ttf" ister (Windows'ta vardır); yoksa yedek yazı tipine düş
_orig_truetype = ImageFont.truetype


def _truetype(name, size=10, *a, **k):
    try:
        return _orig_truetype(name, size, *a, **k)
    except OSError:
        for f in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
            try:
                return _orig_truetype(f, size, *a, **k)
            except OSError:
                pass
        return ImageFont.load_default(size)


ImageFont.truetype = _truetype


def family(name):
    return name.split("_")[0]


def skip_reason(name, d, a):
    if family(name) == "supertml" and d > a.supertml_max_d:
        return f"d={d} > {a.supertml_max_d} (sayılar sığmaz)"
    if name == "bargraph_w1" and d > 100:
        return "d > 100 için bargraph ile aynı ayar"
    return None


def make_method(name, d, a):
    if family(name) == "tinto":
        from TINTOlib.tinto import TINTO
        px = 40 if name == "tinto_p40" else 20
        return TINTO(problem="classification", pixels=px, algorithm="PCA", blur=(name != "tinto_nb"),
                     verbose=False, random_seed=1)
    if family(name) == "igtd":
        from TINTOlib.igtd import IGTD
        g = math.ceil(math.sqrt(d))
        if name == "igtd_big":
            g = max(8, 2 * g) if d <= 100 else g
        return IGTD(problem="classification", scale=[g, g], fea_dist_method="Pearson", image_dist_method="Euclidean",
                    error="squared", max_step=a.igtd_max_step, val_step=50, verbose=False, random_seed=1)
    if family(name) == "supertml":
        from TINTOlib.supertml import SuperTML
        cols = math.ceil(math.sqrt(d))
        cell = 224 // cols
        fs = (224 // cols) / 3.4
        if name == "supertml_big":
            fs = min(fs * 1.4, cell / 2.6)
        fs = int(np.clip(fs, 5, 40))
        return SuperTML(problem="classification", pixels=224, feature_importance=False, font_size=fs, verbose=False,
                        random_seed=1)
    if family(name) == "bargraph":
        from TINTOlib.barGraph import BarGraph
        w, g = {"bargraph": (3, 1), "bargraph_w1": (1, 0), "bargraph_w5": (5, 2)}[name]
        if d > 100:
            w, g = {"bargraph": (1, 0), "bargraph_w1": (1, 0), "bargraph_w5": (2, 1)}[name]
        return BarGraph(problem="classification", pixel_width=w, gap=g, verbose=False)
    if family(name) == "deepinsight":
        from TINTOlib.deepInsight import DeepInsight
        return DeepInsight(image_dim=50, problem="classification",
                           algorithm_rd="KPCA" if name == "deepinsight_kpca" else "PCA", verbose=False, random_seed=1)
    raise ValueError(name)


GRID_LIKE = {"igtd", "bargraph", "deepinsight"}       # piksel = özellik; büyütmede en yakın komşu


def resample_for(name, native, target):
    if family(name) in GRID_LIKE:
        return Image.NEAREST if native <= target else Image.BOX
    return Image.BICUBIC


def generate(name, Z, y, a, tmp):
    """TINTOlib ile görüntüleri tmp klasörüne yazar; satır sırasındaki dosya yollarını döndürür."""
    n, d = Z.shape
    df = pd.DataFrame(Z, columns=[f"f{i}" for i in range(d)])
    df["target"] = y
    m = make_method(name, d, a)
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    m.fit_transform(df, str(tmp))
    csvs = [p for p in tmp.rglob("*.csv") if "images" in pd.read_csv(p, nrows=1).columns]
    assert csvs, f"{name}: görüntü listesi (csv) bulunamadı"
    lst = pd.read_csv(csvs[0])
    assert len(lst) == n, (len(lst), n)
    lab = lst["values"].to_numpy() if "values" in lst.columns else None
    if lab is not None:
        assert np.array_equal(lab.astype(np.int64), y.astype(np.int64)), "görüntü sırası etiketlerle eşleşmiyor"
    return [csvs[0].parent / p for p in lst["images"]]


def _load(p, name, sizes):
    with Image.open(p) as im:
        im = im.convert("RGB")
        nat = max(im.size)
        return [np.asarray(im.resize((s, s), resample_for(name, nat, s))) for s in sizes]


def save_npz_atomic(path, compressed=True, **arrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    (np.savez_compressed if compressed else np.savez)(tmp, **arrs)
    tmp.replace(path)


def load64(paths, name):
    """Görüntüleri 64x64'e getirir (özgün extract(..., keep64=True) ile aynı yeniden örnekleme)."""
    return np.stack([_load(p, name, (64,))[0] for p in paths]).astype(np.uint8)


def selftest():
    rng = np.random.RandomState(0)
    n, d, K = 60, 7, 3
    y = rng.choice(K, n)
    y[:K] = np.arange(K)
    Z = np.clip(rng.rand(n, d) * 0.5 + y[:, None] * 0.2, 0, 1).astype(np.float32)
    a = argparse.Namespace(igtd_max_step=60, supertml_max_d=100)
    tmp = config.ROOT / "rival_tmp_selftest"
    for name in BASE_METHODS.split(","):
        paths = generate(name, Z, y, a, tmp)
        x64 = load64(paths, name)
        assert x64.shape == (n, 64, 64, 3) and x64.dtype == np.uint8
        print(f"{name:12s} 64px {x64.shape}, boş değil: {bool(x64.std() > 0)}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST TAMAM")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=BASE_METHODS)
    ap.add_argument("--keys", default="")
    ap.add_argument("--exclude", default="", help="atlanacak anahtarlar (virgülle)")
    ap.add_argument("--igtd-max-step", type=int, default=1000, dest="igtd_max_step")
    ap.add_argument("--supertml-max-d", type=int, default=100, dest="supertml_max_d")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    keys = a.keys.split(",") if a.keys else [s.key for s in SPECS if s.protocol in ("full", "light")]
    excl = set(a.exclude.split(",")) if a.exclude else set()
    t_all = time.time()
    for key in dict.fromkeys(keys):
        if key in excl:
            print(f"[atla] {key}")
            continue
        prep = None
        for name in a.methods.split(","):
            out64 = config.ROOT / "rival_img64" / key / f"{name}.npz"
            if out64.exists():
                continue
            if prep is None:
                prep = prepare(BY_KEY[key])
                Z = encode_global(prep.X)
                y = np.asarray(prep.y)
            d = Z.shape[1]
            why = skip_reason(name, d, a)
            if why:
                print(f"[uygulanamaz] {key} {name}: {why}")
                continue
            t0 = time.time()
            tmp = config.ROOT / "rival_tmp" / key / name
            try:
                paths = generate(name, Z, y, a, tmp)
                x64 = load64(paths, name)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            save_npz_atomic(out64, X=x64)
            print(f"[tamam] {key} {name}: n={len(Z)}, d={d}, 64px ({time.time() - t0:.0f} sn)", flush=True)
    shutil.rmtree(config.ROOT / "rival_tmp", ignore_errors=True)
    print(f"Toplam: {(time.time() - t_all) / 60:.1f} dk")


if __name__ == "__main__":
    main()
