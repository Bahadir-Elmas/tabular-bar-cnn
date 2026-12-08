import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import charts

KINDS = charts.KINDS


@pytest.mark.parametrize("d", [3, 7, 16, 28, 90, 236, 474])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("color", ["multi", "single"])
def test_shape_and_content(d, kind, color):
    x = np.random.default_rng(d).random(d).astype(np.float32)
    im = charts.render(x, kind, color)
    assert im.shape == (224, 224, 3) and im.dtype == np.uint8
    assert (im != 255).any()                      # boş değil


def test_distinct_rows_distinct_images():
    r = np.random.default_rng(1)
    a, b = r.random(10), r.random(10)
    for kind in KINDS:
        assert not np.array_equal(charts.render(a, kind), charts.render(b, kind))


def test_deterministic_and_order():
    x = np.random.default_rng(2).random(12)
    assert np.array_equal(charts.render(x, "bar"), charts.render(x, "bar"))
    perm = np.random.default_rng(3).permutation(12)
    assert not np.array_equal(charts.render(x, "bar"), charts.render(x, "bar", order=perm))


def test_zero_row():
    for kind in KINDS:
        charts.render(np.zeros(5), kind)


def test_speed():
    X = np.random.default_rng(0).random((200, 16)).astype(np.float32)
    for kind in KINDS:
        t = time.time(); charts.render_batch(X, kind); dt = (time.time() - t) / 200
        print(kind, f"{dt*1000:.1f} ms/görüntü")
        assert dt < 0.05


def test_global_encoding():
    import pandas as pd
    from preprocess import encode_global
    df = pd.DataFrame({"a": [1.0, 5.0, 3.0], "b": ["x", "y", "x"]})
    Z = encode_global(df)
    assert Z.min() >= 0 and Z.max() <= 1 and Z.shape == (3, 2)
    for k in KINDS:
        assert charts.render(Z[0], k, "multi").shape == (224, 224, 3)


def test_flip_keeps_color_with_feature():
    x = np.array([0.2, 0.9, 0.5], dtype=np.float32)
    a = charts.render(x, "bar", "multi", 96)
    b = charts.render(x, "bar", "multi", 96, order=np.arange(3)[::-1].copy())
    pal = charts.palette(3)
    for i in range(3):
        na = int((a == pal[i]).all(-1).sum()); nb = int((b == pal[i]).all(-1).sum())
        assert na > 0 and abs(na - nb) <= 0.1 * na      # renk özelliğe bağlı, çubuk alanı korunur
    # çevirme sırayı tersine çevirir: özellik 0 solda iken sağa gider
    ca = np.where((a == pal[0]).all(-1).any(0))[0].mean(); cb = np.where((b == pal[0]).all(-1).any(0))[0].mean()
    assert ca < 48 < cb
