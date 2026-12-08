"""Veri setine özgü ESA mimarisi araması (sızıntısız): bölme başına doğrulama kaybıyla yapılandırma seçimi.

Arama uzayı (24 yapılandırma = 3 x 2 x 2 x 2):
  derinlik d ∈ {3,4,5} evrişim bloğu, taban genişlik w ∈ {16,32} (kanallar w,2w,4w,...), çekirdek k ∈ {3,5}, dropout p ∈ {0,1; 0,4}.
Blok: Conv(kxk)-BatchNorm-ReLU-MaxPool(2); sonra global ortalama havuzlama, dropout, doğrusal sınıflandırıcı. Sıfırdan eğitim.
AŞAMA 1 (varsayılan): k=3 olan 12 yapılandırma. AŞAMA 2 (--stage 2): kalan 12 (k=5) eklenir; sonuçlar aynı klasörde birleşir.
Her bölmede her yapılandırma, eğitim kümesinin %12'lik sınıf dengeli doğrulama kümesine göre erken durdurmayla eğitilir
(AdamW, kosinüs, veri artırma YOK); test kümesine dokunulmaz; her yapılandırmanın test ölçütleri ve val_ce kaydedilir,
seçim (bölme başına en düşük val_ce) analizde yalnızca val_ce'ye bakılarak yapılır.
Varsayılan veri setleri, sonuçlara bakılmadan, bir kuralla seçilmiştir: 600 ≤ n ≤ 2500 ve özellik sayısı ≤ 100.

Kullanım:
  python arch_search.py --selftest
  python arch_search.py --keys raisin --splits 1 --out archsearch_pilot         # küçük deneme
  python arch_search.py                                                          # aşama 1: 12 yapılandırma, 5 bölme
  python arch_search.py --stage 2                                                # aşama 2: 24 yapılandırma
  python arch_search.py --family bar                                             # çubuk okuyucu ailesi (8 yapılandırma)
"""
import argparse
import copy
import itertools
import time

import numpy as np
import pandas as pd

import config
import splits as S
from render import render_all
from loaders import prepare, seed_for
from preprocess import encode_global
from registry import BY_KEY
from scratch_cnn import metrics, split_val

GRID = [dict(d=d, w=w, k=k, p=p) for d, w, k, p in itertools.product((3, 4, 5), (16, 32), (3, 5), (0.1, 0.4))]
DEFAULT_KEYS = "credit,raisin,german,cmc,yeast,car,human_stress,pistachio,pumpkin,bcw"


BAR_GRID = [dict(fam="bar", w=w, k=k, p=p) for w, k, p in itertools.product((16, 32), (3, 5), (0.1, 0.4))]


def cfg_name(c):
    if c.get("fam") == "bar":
        return f"bar_w{c['w']}_k{c['k']}_p{str(c['p']).replace('.', '')}"
    return f"d{c['d']}_w{c['w']}_k{c['k']}_p{str(c['p']).replace('.', '')}"


class BarReader(__import__("torch").nn.Module):
    """Çubuk grafiği okuyucu: verinin yapısına göre tasarlanmış ESA.
    1) iki yerel evrişim bloğu (64x64 -> 16x16); 2) TAM YÜKSEKLİKLİ (h x 1, h = görüntü/4) evrişim: her sütunun (özelliğin) çubuk
    yüksekliğini bir öznitelik vektörüne okur (16x1 -> 1x16: sütun başına bir vektör); 3) sütunlar arası ilişkiyi öğrenen
    iki 1B evrişim (çekirdek k); 4) genel ortalama havuzlama, dropout, doğrusal sınıflandırıcı."""

    def __init__(self, w, k, p, K, h=16):
        super().__init__()
        nn = __import__("torch").nn
        self.local = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(w, 2 * w, 3, padding=1, bias=False), nn.BatchNorm2d(2 * w), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        c = 4 * w
        self.read = nn.Sequential(nn.Conv2d(2 * w, c, (h, 1), bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.mix = nn.Sequential(
            nn.Conv1d(c, c, k, padding=k // 2, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True),
            nn.Conv1d(c, c, k, padding=k // 2, bias=False), nn.BatchNorm1d(c), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(c, K))

    def forward(self, x):
        h = self.read(self.local(x)).squeeze(2)      # [n, c, 16]
        return self.head(self.mix(h).mean(-1))


def make_net(c, K, size=64):
    if c.get("fam") == "bar":
        return BarReader(c["w"], c["k"], c["p"], K, h=size // 4)
    import torch.nn as nn
    layers, c_in = [], 3
    for i in range(c["d"]):
        ch = c["w"] * 2 ** i
        layers += [nn.Conv2d(c_in, ch, c["k"], padding=c["k"] // 2, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = ch
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(c["p"]), nn.Linear(c_in, K))


def train_cfg(imgs, y, tr_idx, va_idx, te, c, K, dev, epochs, batch, lr, seed, patience):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = make_net(c, K, imgs.shape[-1]).to(dev).to(memory_format=torch.channels_last)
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
                loss = F.cross_entropy(net(prep(ix)).float(), yt[torch.as_tensor(ix, device=dev)])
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
    return torch.softmax(predict(te), -1).cpu().numpy(), best, ep_done


def selftest():
    import torch
    dev = torch.device("cpu")
    rng = np.random.RandomState(0)
    n, d, K = 120, 6, 3
    y = rng.choice(K, n)
    y[:K] = np.arange(K)
    Z = np.clip(rng.rand(n, d) * 0.4 + y[:, None] * 0.25, 0, 1).astype(np.float32)
    imgs = render_all(Z, "bar_multi", 32)
    tr, te = np.arange(0, 90), np.arange(90, 120)
    a, b = split_val(tr, y, 1)
    print(f"{len(GRID)} yapılandırma; aşama 1: {sum(c['k'] == 3 for c in GRID)}")
    for c in (GRID[0], GRID[-1], BAR_GRID[0], BAR_GRID[-1]):
        t0 = time.time()
        p, vl, ep = train_cfg(imgs, y, a, b, te, c, K, dev, 5, 32, 2e-3, 1, 3)
        print(f"{cfg_name(c)}: val_ce={vl:.3f} dönem={ep} test_acc={metrics(y[te], p, K)['acc']:.3f} ({time.time() - t0:.1f} sn)")
    print("SELFTEST TAMAM")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default=DEFAULT_KEYS)
    ap.add_argument("--variant", default="bar_multi")
    ap.add_argument("--family", default="plain", choices=("plain", "bar"), help="plain: genel ESA ailesi; bar: çubuk okuyucu ailesi (8 yapılandırma)")
    ap.add_argument("--stage", type=int, default=1, choices=(1, 2))
    ap.add_argument("--first", type=int, default=0, help="atlanacak ilk bölme sayısı (örn. 5: r5-r9 kullanılır)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="archsearch")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    import torch
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    print(f"cihaz: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    out_dir = config.ROOT / "results" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = BAR_GRID if a.family == "bar" else [c for c in GRID if a.stage == 2 or c["k"] == 3]
    t_all = time.time()
    for key in a.keys.split(","):
        sp = BY_KEY[key]
        payload = S.load_splits(key)
        y = np.asarray(payload["y"])
        K = int(y.max()) + 1
        folds = list(S.iter_folds(payload, "sss"))[a.first: a.first + a.splits]
        out = out_dir / f"{key}.csv"
        done = pd.read_csv(out) if out.exists() else pd.DataFrame()
        ds = set(zip(done["cfg"], done["split_id"])) if len(done) else set()
        if all((cfg_name(c), f[0]) in ds for c in grid for f in folds):
            print(f"[atla] {key}: hepsi hazır")
            continue
        Z = encode_global(prepare(sp).X)
        imgs = render_all(Z, a.variant, a.size)
        try:
            imgs = imgs.to(dev)
        except RuntimeError:
            pass
        for fid, tr, te in folds:
            seed0 = seed_for(key, "scratch", a.variant, fid) % (2 ** 31)     # scratch_cnn.py ile AYNI doğrulama bölmesi
            tr_idx, va_idx = split_val(tr, y, seed0)
            for c in grid:
                nm = cfg_name(c)
                if (nm, fid) in ds:
                    continue
                t1 = time.time()
                p, vl, ep = train_cfg(imgs, y, tr_idx, va_idx, te, c, K, dev, a.epochs, a.batch, a.lr,
                                      seed0 + c.get("d", 9) * 100 + c["w"] + c["k"] * 7, a.patience)
                row = {"split_id": fid, "n_test": len(te), **metrics(y[te], p, K), "key": key, "variant": a.variant,
                       "cfg": nm, "family": c.get("fam", "plain"), **{f"c_{k}": v for k, v in c.items() if k != "fam"}, "val_ce": vl, "epochs": ep,
                       "size": a.size, "seconds": round(time.time() - t1, 1)}
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(out, index=False)
                ds.add((nm, fid))
                print(f"[tamam] {key} {nm} {fid}: val_ce={vl:.3f} f1={row['macro_f1']:.4f} (dönem {ep}, {row['seconds']:.0f} sn)")
        del imgs
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Toplam: {(time.time() - t_all) / 60:.1f} dk -> {out_dir}")


if __name__ == "__main__":
    main()
