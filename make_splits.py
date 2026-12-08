"""Bölme dosyalarını üretir.  Örnekler:
    python make_splits.py                       # full + light protokol (23 veri seti)
    python make_splits.py --protocol extended   # genişletilmiş havuz
    python make_splits.py --keys iris,wine --force
"""
import argparse
import sys
import traceback

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import pandas as pd

import config
import splits as S
from loaders import prepare
from registry import SPECS, BY_KEY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="full,light", help="virgülle: full,light,extended")
    ap.add_argument("--keys", default="", help="yalnızca bu anahtarlar")
    ap.add_argument("--force", action="store_true", help="var olan bölmelerin üzerine yaz")
    a = ap.parse_args()

    protos = set(a.protocol.split(","))
    specs = [BY_KEY[k] for k in a.keys.split(",")] if a.keys else [s for s in SPECS if s.protocol in protos]
    rows, failed = [], []
    for sp in specs:
        out = config.SPLITS / f"{sp.key}.json.gz"
        if out.exists() and not a.force:
            print(f"[atla] {sp.key}: bölme dosyası var (yeniden üretmek için --force)")
            continue
        try:
            prep = prepare(sp)
            groups = prep.groups
            sp_ = S.make_splits(prep.y, sp.key, groups)
            S.save_splits(prep, sp_, out)
            ver = S.verify(S.load_splits(sp.key), groups)
            row = {"key": sp.key, "name": sp.name, "protocol": sp.protocol, **prep.info, **ver,
                   "dropped_classes": "; ".join(prep.info["dropped_classes"])}
            rows.append(row)
            print(f"[tamam] {sp.key}: {prep.info['n_final']} satır, {prep.info['n_classes']} sınıf, "
                  f"{prep.info['n_features']} özellik" + (" (alt örneklendi)" if prep.info["cap_applied"] else ""))
        except Exception as e:  # tek veri seti hatası diğerlerini durdurmasın
            failed.append((sp.key, repr(e)))
            print(f"[HATA] {sp.key}: {e}")
            traceback.print_exc(limit=1)
    if rows:
        config.SPLITS.mkdir(parents=True, exist_ok=True)
        path = config.SPLITS / "summary.csv"
        df = pd.DataFrame(rows)
        if path.exists() and not a.force:
            df = pd.concat([pd.read_csv(path), df]).drop_duplicates("key", keep="last")
        df.to_csv(path, index=False)
        print(f"Özet: {path}")
    if failed:
        print("\nBaşarısızlar:")
        for k, m in failed:
            print(" -", k, m)
        sys.exit(1)


if __name__ == "__main__":
    main()
