"""Normalize (0-1) tablo satırlarını grafik görüntüsüne çevirir. Eksensiz, etiketsiz, 3 kanallı uint8.

Tür (kind): bar | lollipop | polar_bar | barwrap (satıra sarılmış çubuk)
Renk (color): single (tek renk) | multi (özellik başına sabit renk, HSV paleti)
Sıra (order): None (orijinal sütun sırası) | 1-B dizi (özellik permütasyonu; bkz. corr_order)
Büyük d: çizim ~2 px/özellik genişliğinde yapılıp size'a küçültülür (kutu süzgeci), bilgi kaybı en aza iner.
"""
import numpy as np
from PIL import Image, ImageDraw

KINDS = ("bar", "lollipop", "polar_bar", "barwrap")
SINGLE = (31, 119, 180)
BG = (255, 255, 255)


def palette(d: int) -> np.ndarray:
    """d özellik için sabit, ayırt edilebilir renkler (altın oran ile ton, değişken parlaklık)."""
    import colorsys
    cols = []
    for i in range(d):
        h = (i * 0.618033988749895) % 1.0
        v = 0.95 if i % 2 == 0 else 0.75
        cols.append(tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, 0.80, v)))
    return np.array(cols, dtype=np.uint8)

def _finish(img: Image.Image, size: int) -> np.ndarray:
    if img.size != (size, size):
        img = img.resize((size, size), Image.BOX)
    return np.asarray(img, dtype=np.uint8)

def _colors(d, color):
    return palette(d) if color == "multi" else np.tile(np.array(SINGLE, dtype=np.uint8), (d, 1))


def render(x: np.ndarray, kind: str = "bar", color: str = "multi", size: int = 224, order=None, rot: float = 0.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if order is not None:
        x = x[order]
    d = len(x)
    cols = _colors(d, color)
    if order is not None and color == "multi":
        cols = cols[order]          # renk özelliğe bağlı kalsın, konuma değil
    fn = {"bar": _bar, "lollipop": _lollipop, "polar_bar": _polar_bar, "barwrap": _barwrap}[kind]
    if kind == "polar_bar":
        return fn(x, cols, size, rot)           # rot: başlangıç açısına eklenen derece
    return fn(x, cols, size)


def _bar_dense(x, cols, size):
    """d > size: her piksel sütununa düşen özelliklerin en yükseği çizilir (renk de o özelliğin rengi);
    ince çubuklar küçültmede solmaz."""
    d = len(x)
    H = size
    img = np.full((H, size, 3), 255, np.uint8)
    col_of = (np.arange(d) * size // d)
    for c in range(size):
        idx = np.where(col_of == c)[0]
        if len(idx) == 0:
            continue
        j = idx[np.argmax(x[idx])]
        h = int(round(float(x[j]) * (H - 1)))
        if h > 0:
            img[H - h:, c] = cols[j]
    return img


def _bar(x, cols, size):
    d = len(x)
    if d > size:
        return _bar_dense(x, cols, size)
    px = max(1, int(np.ceil(size / d)))        # özellik başına piksel (>=1)
    W = max(size, d * px) if d > size else size
    # d <= size: genişliği d'ye tam bölünür yapıp çubuklar arası 1 px boşluk bırak
    H = size
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    if d <= size // 4:
        bw = W / d
        gap = max(1, int(round(bw * 0.15)))
        for i, v in enumerate(x):
            x0 = int(round(i * bw)); x1 = int(round((i + 1) * bw)) - gap
            h = int(round(v * (H - 1)))
            if h > 0:
                dr.rectangle([x0, H - h, max(x0, x1 - 1), H - 1], fill=tuple(cols[i]))
    else:
        W2 = max(size, d * 2) if d * 2 > size else size
        if W2 != W:
            img = Image.new("RGB", (W2, H), BG); dr = ImageDraw.Draw(img); W = W2
        bw = W / d
        for i, v in enumerate(x):
            x0 = int(round(i * bw)); x1 = max(x0 + 1, int(round((i + 1) * bw)))
            h = int(round(v * (H - 1)))
            if h > 0:
                dr.rectangle([x0, H - h, x1 - 1, H - 1], fill=tuple(cols[i]))
    return _finish(img, size)


def _lollipop(x, cols, size):
    """Lolipop: ince dikey çubuk + tepe dairesi; yerleşim çubuk grafiğiyle aynı (özellik başına sabit sütun)."""
    d = len(x)
    S = size * 2
    img = Image.new("RGB", (S, S), BG)
    dr = ImageDraw.Draw(img)
    m = 10
    xs = (np.arange(d) + 0.5) * (S / d)
    top = (S - 1 - m) - x * (S - 1 - 2 * m)
    base = S - 1 - m
    w = 3 if d <= 60 else 1
    r = int(np.clip(S / d * 0.35, 3, 12)) if d <= 80 else 0
    for i in range(d):
        c = tuple(cols[i])
        dr.line([(xs[i], base), (xs[i], top[i])], fill=c, width=w)
        if r:
            dr.ellipse([xs[i] - r, top[i] - r, xs[i] + r, top[i] + r], fill=c)
    return _finish(img, size)


def wrap_rows(d: int) -> int:
    """Satıra sarma kuralı (önceden sabit): d <= 20 ise tek satır (düz çubukla aynı),
    aksi hâlde ceil(sqrt(d/8)) satır. Örnek: 22-32 -> 2, 34-72 -> 3, 90 -> 4, 236 -> 6, 474 -> 8."""
    return 1 if d <= 20 else int(np.ceil(np.sqrt(d / 8.0)))


def _barwrap(x, cols, size):
    """Satıra sarılmış çubuk grafiği: d özellik, R satıra soldan sağa, yukarıdan aşağıya dizilir.
    Her özelliğin yeri ve rengi sabittir; satırlar ince gri çizgiyle ayrılır. 2x çizilip küçültülür."""
    d = len(x)
    R = wrap_rows(d)
    if R == 1:
        return _bar(x, cols, size)
    C = int(np.ceil(d / R))
    S = size * 2
    img = Image.new("RGB", (S, S), BG)
    dr = ImageDraw.Draw(img)
    rh = S / R
    bw = S / C
    gap = 1 if bw >= 4 else 0
    for i, v in enumerate(x):
        r, c = divmod(i, C)
        y_base = int(round((r + 1) * rh)) - 2          # satır tabanı (ayırıcı çizginin hemen üstü)
        y_top_lim = int(round(r * rh)) + 1
        hmax = y_base - y_top_lim
        h = int(round(float(v) * hmax))
        x0 = int(round(c * bw)); x1 = max(x0, int(round((c + 1) * bw)) - 1 - gap)
        if h > 0:
            dr.rectangle([x0, y_base - h + 1, x1, y_base], fill=tuple(cols[i]))
    for r in range(1, R):
        y = int(round(r * rh)) - 1
        dr.line([(0, y), (S - 1, y)], fill=(160, 160, 160), width=1)
    return _finish(img, size)


def corr_order(Z_train: np.ndarray) -> np.ndarray:
    """Özellik sırası YALNIZCA eğitim satırlarından: 1 - |korelasyon| uzaklığıyla ortalama bağlantılı
    hiyerarşik kümeleme, en iyi yaprak sırası. Etiket kullanılmaz. Sabit sütunların korelasyonu 0 sayılır."""
    from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
    from scipy.spatial.distance import squareform
    d = Z_train.shape[1]
    if d < 3:
        return np.arange(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(Z_train, rowvar=False)
    C = np.nan_to_num(C, nan=0.0)
    D = 1.0 - np.abs(C)
    np.fill_diagonal(D, 0.0)
    D = np.clip((D + D.T) / 2, 0.0, None)
    y = squareform(D, checks=False)
    L = linkage(y, method="average")
    L = optimal_leaf_ordering(L, y)
    return leaves_list(L)


def _polar_bar(x, cols, size, rot=0.0):
    """Kutupsal çubuk (gül diyagramı): d eşit dilim, yarıçap 0.04 + 0.92*değer."""
    d = len(x)
    S = size * 2
    img = Image.new("RGB", (S, S), BG)
    dr = ImageDraw.Draw(img)
    c0 = S / 2
    R = S / 2 - 10
    w = 360.0 / d
    for i, v in enumerate(x):
        r = R * (0.04 + 0.92 * float(v))
        a0 = -90.0 + rot + i * w
        dr.pieslice([c0 - r, c0 - r, c0 + r, c0 + r], a0, a0 + w, fill=tuple(cols[i]),
                    outline=(255, 255, 255) if d <= 60 else None, width=1)
    return _finish(img, size)


def render_batch(X: np.ndarray, kind="bar", color="multi", size=224, order=None, rot=0.0) -> np.ndarray:
    out = np.empty((len(X), size, size, 3), dtype=np.uint8)
    for i in range(len(X)):
        out[i] = render(X[i], kind, color, size, order, rot)
    return out
