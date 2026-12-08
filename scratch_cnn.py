"""Sıfırdan eğitilen küçük ESA ailesi (ön eğitimsiz) ve iç doğrulamayla mimari seçimi.

Amaç: görüntü yöntemine de klasik yöntemlerle aynı türde bir ayar bütçesi vermek. Mimari ailesi: d ∈ {2,3,4} evrişim
bloğu (Conv3x3-BN-ReLU-MaxPool) × taban genişlik w ∈ {16,32} (kanallar w, 2w, 4w, 8w), ardından global ortalama
havuzlama, dropout 0,3 ve doğrusal sınıflandırıcı: 6 aday mimari; veri artırma yok. Her SSS bölmesinde her aday, eğitim kümesinin
%12'lik sınıf dengeli doğrulama kümesine göre erken durdurmayla eğitilir (AdamW, kosinüs);
test kümesine dokunulmaz. Her (varyant, bölme, mimari) için test ölçütleri ve doğrulama log-kaybı (val_ce) kaydedilir;
seçim (bölme başına en düşük val_ce) analiz aşamasında yalnızca val_ce'ye bakılarak yapılır (sızıntısız).
Aynı paylaşılan bölmelerin ilk N SSS bölmesi kullanılır (render.py). Görüntüler bir kez çizilir, GPU'da uint8.

Kullanım:
  python scratch_cnn.py --selftest
  python scratch_cnn.py --keys wine,car,pistachio --splits 3 --out scratch_pilot       # pilot
  python scratch_cnn.py --splits 5                                                       # 23 veri seti
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

import config
import splits as S
from render import render_all, VAL_FRAC

PER_FOLD_KINDS = ("barord",)              # özellik sırası yalnızca eğitim satırlarından; test satırları girmez


def render_fold(Z, variant, size, tr, batch=256):
    """Özellik sırası (korelasyon kümelemesi) YALNIZCA bu bölmenin eğitim satırlarından (tr) hesaplanır;
    eğitim ve test satırlarının hepsi aynı sırayla çizilir. Etiket kullanılmaz."""
    import charts
    import torch
    kind, _, color = variant.rpartition("_")
    Ztr = Z[np.asarray(tr)]
    assert kind == "barord", kind
    kind, order = "bar", charts.corr_order(Ztr)    # çubuk, özellikler eğitim korelasyonuna göre sıralı
    out = []
    for s in range(0, len(Z), batch):
        out.append(torch.from_numpy(charts.render_batch(Z[s:s + batch], kind, color, size, order=order)).permute(0, 3, 1, 2).contiguous())
    return torch.cat(out, 0)
from loaders import prepare, seed_for
from preprocess import encode_global
from registry import SPECS, BY_KEY

ARCHS = [(d, w) for d in (2, 3, 4) for w in (16, 32)]


def arch_name(d, w):
    return f"cnn_d{d}_w{w}"


def make_cnn(d, w, K):
    import torch.nn as nn
    layers, c_in = [], 3
    for i in range(d):
        c = w * 2 ** i
        layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = c
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c_in, K))


def train_one(imgs, y, tr_idx, va_idx, te, d, w, K, dev, epochs, batch, lr, seed, patience):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = make_cnn(d, w, K).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    yt = torch.as_tensor(y, device=dev)

    def prep(ix):
        x = imgs[torch.as_tensor(ix, device=imgs.device)].to(dev, non_blocking=True).float().div_(255.0)
        return ((x - 0.5) / 0.25).contiguous(memory_format=torch.channels_last)

    def predict(ix, bs=512):
        net.eval()
        out = []
        with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for s in range(0, len(ix), bs):
                out.append(net(prep(ix[s:s + bs])).float())
        return torch.cat(out, 0)

    best, best_state, bad, ep_done = 1e9, None, 0, 0
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch):
            ix = perm[s:s + batch]
            if len(ix) < 2:
                continue
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                xb = prep(ix)
                loss = F.cross_entropy(net(xb).float(), yt[torch.as_tensor(ix, device=dev)])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        ep_done = ep + 1
        vl = F.cross_entropy(predict(va_idx), yt[torch.as_tensor(va_idx, device=dev)]).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    p = torch.softmax(predict(te), -1).cpu().numpy()
    return p, best, ep_done


def metrics(yt, p, K):
    pred = p.argmax(1)
    try:
        auc = roc_auc_score(yt, p[:, 1]) if K == 2 else \
            roc_auc_score(yt, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=list(range(K)))
    except ValueError:
        auc = float("nan")
    return {"acc": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro"),
            "bal_acc": balanced_accuracy_score(yt, pred), "auc": auc}


def split_val(tr, y, seed):
    try:
        a, b = train_test_split(np.arange(len(tr)), test_size=VAL_FRAC, stratify=y[tr], random_state=seed)
    except ValueError:
        a, b = train_test_split(np.arange(len(tr)), test_size=VAL_FRAC, random_state=seed)
    return tr[a], tr[b]


def selftest():
    import torch
    dev = torch.device("cpu")
    rng = np.random.RandomState(0)
    n, d, K = 120, 6, 3
    y = rng.choice(K, n)
    y[:K] = np.arange(K)
    Z = np.clip(rng.rand(n, d) * 0.4 + y[:, None] * 0.25, 0, 1).astype(np.float32)
    imgs = render_all(Z, "bar_multi", 32)
    tr = np.arange(0, 90)
    te = np.arange(90, 120)
    a, b = split_val(tr, y, 1)
    for (dd, w) in [(2, 16), (4, 32), (3, 16)]:
        t0 = time.time()
        p, vl, ep = train_one(imgs, y, a, b, te, dd, w, K, dev, 6, 32, 2e-3, 1, 3)
        m = metrics(y[te], p, K)
        print(f"{arch_name(dd, w)}: val_ce={vl:.3f} dönem={ep} test_acc={m['acc']:.3f} ({time.time() - t0:.1f} sn), p toplamı={p.sum(1).mean():.3f}")
    print("SELFTEST TAMAM")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="")
    ap.add_argument("--variants", default="bar_multi")
    ap.add_argument("--aug", default="none", choices=["none"], help="veri artırma yok (sonuç dosyalarındaki 'aug' sütunu için)")
    ap.add_argument("--first", type=int, default=0, help="atlanacak ilk bölme sayısı (örn. 5: r5-r9 kullanılır)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="scratch")
    ap.add_argument("--archs", default="", help="örn. 3x32,4x16,4x32 (derinlik x genişlik); boş: 6 mimarinin tümü")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    import torch
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    print(f"cihaz: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    global ARCHS
    if a.archs:
        ARCHS = [tuple(int(t) for t in x.split("x")) for x in a.archs.split(",")]
    out_dir = config.ROOT / "results" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [BY_KEY[k] for k in a.keys.split(",")] if a.keys else [s for s in SPECS if s.protocol in ("full", "light")]
    t_all = time.time()
    for sp in specs:
        payload = S.load_splits(sp.key)
        y = np.asarray(payload["y"])
        K = int(y.max()) + 1
        folds = list(S.iter_folds(payload, "sss"))[a.first: a.first + a.splits]
        out = out_dir / f"{sp.key}.csv"
        done = pd.read_csv(out) if out.exists() else pd.DataFrame()
        ds = set(zip(done["variant"], done["arch"], done["split_id"])) if len(done) else set()
        augs = a.aug.split(",")
        nm_ = lambda ar, ag: arch_name(*ar)
        todo_v = [v for v in a.variants.split(",") if any((v, nm_(ar, ag), f[0]) not in ds for ar in ARCHS for ag in augs
                                                          for f in folds)]
        if not todo_v:
            print(f"[atla] {sp.key}: hepsi hazır")
            continue
        Z = encode_global(prepare(sp).X)
        for v in todo_v:
            vaugs = augs
            per_fold = v.rpartition("_")[0] in PER_FOLD_KINDS     # başvurusu eğitim satırlarından hesaplanan grafikler
            imgs = None if per_fold else render_all(Z, v, a.size)
            if imgs is not None:
                try:
                    imgs = imgs.to(dev)
                except RuntimeError:
                    pass
            for fid, tr, te in folds:
                if per_fold:
                    imgs = render_fold(Z, v, a.size, tr)
                    try:
                        imgs = imgs.to(dev)
                    except RuntimeError:
                        pass
                seed0 = seed_for(sp.key, "scratch", v, fid)
                tr_idx, va_idx = split_val(tr, y, seed0 % (2 ** 31))
                for (dd, w), ag in [(ar, ag) for ag in vaugs for ar in ARCHS]:
                    an = nm_((dd, w), ag)
                    if (v, an, fid) in ds:
                        continue
                    t1 = time.time()
                    p, vl, ep = train_one(imgs, y, tr_idx, va_idx, te, dd, w, K, dev, a.epochs, a.batch, a.lr,
                                          seed0 % (2 ** 31) + dd * 10 + w, a.patience)
                    row = {"split_id": fid, "n_test": len(te), **metrics(y[te], p, K), "key": sp.key,
                           "protocol": fid.split("-")[0], "variant": v, "arch": an, "aug": ag, "val_ce": vl, "epochs": ep,
                           "size": a.size, "seconds": round(time.time() - t1, 1)}
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(out, index=False)
                    print(f"[tamam] {sp.key} {v} {an} {fid}: val_ce={vl:.3f} f1={row['macro_f1']:.4f} "
                          f"(dönem {ep}, {row['seconds']:.0f} sn)")
            del imgs
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    print(f"Toplam: {(time.time() - t_all) / 60:.1f} dk -> {out_dir}")


if __name__ == "__main__":
    main()
