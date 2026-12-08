"""Recompute the numbers reported in the paper from the stored results.

Usage (from the repository root):
    python analysis/reproduce.py              # prints all sections
    python analysis/reproduce.py --csv out/   # also writes the per-data-set tables as CSV files

Inputs (all in this repository):
    splits/<key>.json.gz                        class labels (y) of the 23 data sets
    results/archcv/<key>.csv                    CNN trained from scratch, multicolor bar chart, 24 configurations x 10 outer folds
    results/archcv_rakip_<method>/<key>.csv     the same protocol with the images of five competing encodings
    results/archcv_g2d_kat/<key>.csv            the same protocol with fold-wise (train-only) preprocessing
    results/probs/<folder>.npz                  outer-test class probabilities of every configuration and fold
                                                (release asset results_probs.zip; extract in the repository root)
                                                (array '<key>__cv-r0-fX__<configuration>' and '<key>__cv-r0-fX__test_idx')
    results/tabular/, results/tabular_wide/     six tabular methods (main and extended tuning budget)
    results/tabpfn/                             TabPFN v2 with default settings
    results/preliminary/                        chart type and resolution experiments (Table 11)
    analysis/dataset_meta.csv                   number of features and of categorical features (Table 2)

Selection rule of the image methods: in each outer fold, configurations are ranked by the mean inner validation
log-loss (column val_ce); the outer test results are never used for selection, except for the explicitly labelled
optimistic upper bound ("best by test").
"""
import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata, spearmanr, wilcoxon
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = ["catboost", "lgbm", "rf", "xgb", "mlp", "lr"]
TAB_NAME = {"catboost": "CatBoost", "lgbm": "LightGBM", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP",
            "lr": "Logistic regression"}
RIVALS = ["bargraph", "igtd", "deepinsight", "supertml", "tinto"]
RIVAL_NAME = {"bargraph": "BarGraph", "igtd": "IGTD", "deepinsight": "DeepInsight", "supertml": "SuperTML",
              "tinto": "TINTO"}
TIE = 0.05            # points; |difference| <= TIE counts as a tie
OUT_CSV = None


# ----------------------------------------------------------------------------------------------- helpers
def section(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


def labels(key):
    with gzip.open(os.path.join(ROOT, "splits", f"{key}.json.gz"), "rt", encoding="utf-8") as f:
        return np.asarray(json.load(f)["y"])


def read_folder(folder):
    files = sorted(glob.glob(os.path.join(RES, folder, "*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_probs(folder):
    """results/probs/<folder>.npz -> {key: {'cv-r0-fX__<cfg>': array, 'cv-r0-fX__test_idx': array, ...}}"""
    path = os.path.join(RES, "probs", f"{folder}.npz")
    if not os.path.exists(path):
        sys.exit(f"Missing {os.path.relpath(path, ROOT)}. Download results_probs.zip from the release v1.0.0 assets "
                 f"of the repository and extract it in the repository root (it creates results/probs/).")
    out = {}
    with np.load(path) as z:
        for name in z.files:
            key, rest = name.split("__", 1)
            out.setdefault(key, {})[rest] = z[name]
    return out


def metrics(yt, p, K):
    """Same definitions as scratch_cnn.metrics."""
    pred = p.argmax(1)
    try:
        auc = roc_auc_score(yt, p[:, 1]) if K == 2 else \
            roc_auc_score(yt, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=list(range(K)))
    except ValueError:
        auc = float("nan")
    return {"acc": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro"),
            "bal_acc": balanced_accuracy_score(yt, pred), "auc": auc}


def ensembles(folder, ref_test_idx=None):
    """Per (data set, outer fold): top-1/3/5 by inner validation loss, all 24, and best by test (upper bound)."""
    df = read_folder(folder)
    rows, test_idx = [], {}
    probs = load_probs(folder)
    for key in sorted(df.key.unique()):
        y = labels(key)
        K = int(y.max()) + 1
        P = probs[key]
        for fid, g in df[df.key == key].groupby("split_id"):
            assert len(g) == 24, (folder, key, fid, len(g))
            te = P[f"{fid}__test_idx"]
            test_idx[(key, fid)] = te
            if ref_test_idx is not None:
                assert np.array_equal(te, ref_test_idx[(key, fid)]), (folder, key, fid, "different outer test set")
            yt = y[te]
            g = g.sort_values("val_ce")
            cfgs = list(g.cfg)
            row = {"key": key, "fid": fid, "n_test": len(te)}
            for nm, k in (("top1", 1), ("top3", 3), ("top5", 5), ("all24", 24)):
                m = metrics(yt, np.mean([P[f"{fid}__{c}"] for c in cfgs[:k]], 0), K)
                for mk, v in m.items():
                    row[f"{nm}_{mk}"] = v
            row["oracle_macro_f1"] = g.macro_f1.max()          # best configuration by outer test macro-F1
            row["top5_cfgs"] = ";".join(cfgs[:5])
            rows.append(row)
    return pd.DataFrame(rows), test_idx


def per_dataset(F, col):
    return F.groupby("key")[col].mean() * 100


def compare(a, b):
    """a - b at the data set level: mean difference, W/T/L, Wilcoxon p (zero differences dropped)."""
    d = (a - b).dropna()
    nz = d[d.abs() > 1e-9]
    p = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
    return dict(n=len(d), diff=d.mean(), W=int((d > TIE).sum()), T=int((d.abs() <= TIE).sum()), L=int((d < -TIE).sum()),
                p=p)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def avg_ranks(X):
    """Average rank per method (1 = best). Values equal up to 1e-6 points are ties (floating-point noise)."""
    X = X.round(6)
    return pd.Series(np.array([rankdata(-X.loc[k].values) for k in X.index]).mean(0), index=X.columns)


def friedman(X):
    X = X.round(6)
    return friedmanchisquare(*[X[c] for c in X.columns]).pvalue


def tost(d, margin):
    n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); df = n - 1
    p_t = max(stats.t.sf((m + margin) / se, df), stats.t.cdf((m - margin) / se, df))
    ci = (m - stats.t.ppf(0.95, df) * se, m + stats.t.ppf(0.95, df) * se)
    p_w = max(wilcoxon(d + margin, alternative="greater").pvalue, wilcoxon(d - margin, alternative="less").pvalue)
    return m, ci, p_t, p_w


def bayes(a, b, rope):
    from baycomp import SignedRankTest
    return SignedRankTest.probs(a.values, b.values, rope=rope, nsamples=50000, random_state=0)


def ci_mean(d, level=0.95):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return d.mean() - h, d.mean() + h


def save(df, name):
    if OUT_CSV:
        os.makedirs(OUT_CSV, exist_ok=True)
        df.to_csv(os.path.join(OUT_CSV, name))


def fmt(c):
    return f"{c['diff']:+.2f}  {c['W']}/{c['T']}/{c['L']}  p={c['p']:.3g}"


# ----------------------------------------------------------------------------------------------- main
def main():
    global OUT_CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="", help="directory for the per-data-set tables (optional)")
    ap.add_argument("--no-bayes", action="store_true", help="skip the Bayesian signed-rank tests (needs baycomp)")
    a = ap.parse_args()
    OUT_CSV = a.csv or None
    pd.set_option("display.width", 200)
    meta = pd.read_csv(os.path.join(ROOT, "analysis", "dataset_meta.csv")).set_index("key")

    # ---------------- data
    cnn, ref = ensembles("archcv")
    riv = {r: ensembles(f"archcv_rakip_{r}", ref)[0] for r in RIVALS}
    tab = read_folder("tabular")
    tab_cv = tab[tab.split_id.str.startswith("cv-r0-")]
    assert (tab_cv.groupby(["key", "method"]).size() == 10).all()
    T = tab_cv.groupby(["key", "method"]).macro_f1.mean().unstack()[TAB] * 100
    tp = read_folder("tabpfn")
    tp = tp[(tp.method == "tabpfn_v2") & tp.split_id.str.startswith("cv-r0-")]
    tpp = load_probs("tabpfn")
    for key in tp.key.unique():                                   # same outer test sets as the CNN
        for fid in tp[tp.key == key].split_id:
            assert np.array_equal(tpp[key][f"{fid}__test_idx"], ref[(key, fid)]), (key, fid)
    TP = tp.groupby("key").macro_f1.mean() * 100
    X = pd.DataFrame({"cnn": per_dataset(cnn, "top5_macro_f1")}).join(T)
    X["tabpfn"] = TP
    n = pd.Series({k: len(labels(k)) for k in X.index})

    # ---------------- Table 3 and Fig. 3
    section("Table 3 / Fig. 3: CNN ensemble (top 5) vs six tabular methods, 23 data sets, 10 outer folds (cv-r0)")
    cols = ["cnn"] + TAB
    rk = avg_ranks(X[cols])
    comps = {m: compare(X.cnn, X[m]) for m in TAB}
    adj = dict(zip(TAB, holm([comps[m]["p"] for m in TAB])))
    print(f"{'Method':22s} {'Mean':>7s} {'Rank':>6s} {'CNN-m':>7s} {'W/T/L':>8s} {'p':>8s} {'p(Holm)':>8s}")
    print(f"{'CNN ensemble (top 5)':22s} {X.cnn.mean():7.2f} {rk['cnn']:6.2f}")
    for m in sorted(TAB, key=lambda m: rk[m]):
        c = comps[m]
        print(f"{TAB_NAME[m]:22s} {X[m].mean():7.2f} {rk[m]:6.2f} {c['diff']:+7.2f} {c['W']:>2d}/{c['T']}/{c['L']:<2d}  "
              f"{c['p']:8.3f} {adj[m]:8.3f}")
    c = compare(X.cnn, X.tabpfn)
    print(f"{'TabPFN v2 (reference)':22s} {X.tabpfn.mean():7.2f} {'-':>6s} {c['diff']:+7.2f} {c['W']:>2d}/{c['T']}/{c['L']:<2d}  "
          f"{c['p']:8.3f}   (unadjusted)")
    k, N = len(cols), len(X)
    q = 2.949                                                    # Studentized range / sqrt(2), alpha = 0.05, k = 7
    print(f"Friedman p = {friedman(X[cols]):.3f};  Nemenyi CD = "
          f"{q * np.sqrt(k * (k + 1) / (6 * N)):.2f} ranks (k = {k}, N = {N})")
    save(X, "table3_per_dataset.csv")

    # ---------------- Table 4 and selection optimism
    section("Table 4: selection of the CNN by nested cross-validation (mean macro-F1 over 23 data sets)")
    S = pd.DataFrame({c: per_dataset(cnn, f"{c}_macro_f1") for c in ("top5", "top3", "top1", "all24", "oracle")})
    for c, nm in (("top5", "Top 5 (main method)"), ("top3", "Top 3"), ("top1", "Best single (by inner loss)"),
                  ("all24", "All 24"), ("oracle", "Best by test (optimistic upper bound)")):
        print(f"  {nm:40s} {S[c].mean():6.2f}")
    print("  Top 5 - All 24:          ", fmt(compare(S.top5, S.all24)))
    c = compare(S.top1, X.catboost)
    m_, ci, pt, _ = tost(S.top1 - X.catboost, 1.0)
    print(f"  Best single - CatBoost:   {fmt(c)};  TOST(+-1) p = {pt:.2g}")
    small = n[n < 1000].index
    for base, nm in (("top1", "best single"), ("top5", "top-5 ensemble")):
        d = S.oracle - S[base]
        lo, hi = ci_mean(d)
        print(f"  Optimism (best by test - {nm}): {d.mean():.2f} (95% CI {lo:.2f} to {hi:.2f});  "
              f"n < 1,000: {d[small].mean():.2f} ({len(small)} sets), others: {d.drop(small).mean():.2f}")
    print(f"  Best by test - CatBoost: {S.oracle.mean() - X.catboost.mean():+.2f};  - TabPFN: "
          f"{S.oracle.mean() - X.tabpfn.mean():+.2f}")
    print(S.round(2).to_string())
    save(S, "table4_per_dataset.csv")

    # ---------------- Table 5
    section("Table 5: four metrics, means over 23 data sets (%)")
    rows = {"CNN ensemble (top 5)": {m: (cnn.groupby("key")[f"top5_{m}"].mean() * 100).mean()
                                     for m in ("acc", "bal_acc", "macro_f1", "auc")}}
    for m in TAB:
        g = tab_cv[tab_cv.method == m].groupby("key")
        rows[TAB_NAME[m]] = {c: (g[c].mean() * 100).mean() for c in ("acc", "bal_acc", "macro_f1", "auc")}
    g = tp.groupby("key")
    rows["TabPFN v2 (reference)"] = {c: (g[c].mean() * 100).mean() for c in ("acc", "bal_acc", "macro_f1", "auc")}
    print(pd.DataFrame(rows).T.rename(columns={"acc": "Accuracy", "bal_acc": "Balanced acc.", "macro_f1": "Macro-F1",
                                                "auc": "AUC"}).round(2).to_string())

    # ---------------- selected architectures (needs torch)
    section("Selected architectures (top-5 configurations in every outer fold; 23 x 10 x 5 = 1,150 instances)")
    sel = pd.Series([c for s in cnn.top5_cfgs for c in s.split(";")])
    depth = sel.str.extract(r"d(\d)")[0].astype(int)
    print("  share by number of convolution blocks:", (depth.value_counts(normalize=True) * 100).round(1).to_dict())
    try:
        sys.path.insert(0, ROOT)
        from arch_search import GRID, cfg_name, make_net
        npar = {}
        for key in X.index:
            K = int(labels(key).max()) + 1
            for c in GRID:
                npar[(key, cfg_name(c))] = sum(p.numel() for p in make_net(c, K).parameters())
        cnt = pd.Series([npar[(k, c)] for k, s in zip(cnn.key, cnn.top5_cfgs) for c in s.split(";")])
        print(f"  parameters: median {cnt.median() / 1e3:.0f}k, quartiles {cnt.quantile(.25) / 1e3:.0f}k-"
              f"{cnt.quantile(.75) / 1e6:.2f}M, min {cnt.min() / 1e3:.0f}k, max {cnt.max() / 1e6:.2f}M")
    except ImportError as e:
        print(f"  (parameter counts skipped: {e})")

    # ---------------- TabPFN
    section("TabPFN v2 vs CNN ensemble (Section IV-A, 5)")
    d = X.tabpfn - X.cnn
    c = compare(X.tabpfn, X.cnn)
    print(f"  TabPFN - CNN: {fmt(c)};  TabPFN - CatBoost: {X.tabpfn.mean() - X.catboost.mean():+.2f}")
    print(f"  n < 1,000: {d[small].mean():+.2f};  others: {d.drop(small).mean():+.2f};  "
          f"Spearman with n: rho = {spearmanr(d, n[d.index]).statistic:.2f}, p = {spearmanr(d, n[d.index]).pvalue:.3f}")
    print("  largest TabPFN advantages:", d.sort_values(ascending=False).head(5).round(1).to_dict())

    # ---------------- Tables 6, 7, 8
    section("Tables 6-7: six image encodings with the same CNN protocol (64 x 64, top 5 of 24)")
    R = pd.DataFrame({"bar": X.cnn})
    for r in RIVALS:
        R[r] = per_dataset(riv[r], "top5_macro_f1")
    common = R.dropna().index
    rk6 = avg_ranks(R.loc[common])
    rc = {r: compare(R.bar, R[r]) for r in RIVALS}
    adj = dict(zip(RIVALS, holm([rc[r]["p"] for r in RIVALS])))
    print(f"{'Encoding':12s} {'Mean':>7s} {'n':>3s} {'Rank21':>7s} {'Bar-enc':>8s} {'W/T/L':>8s} {'p':>8s} {'p(Holm)':>8s}")
    print(f"{'Bar (ours)':12s} {R.bar.mean():7.2f} {R.bar.count():3d} {rk6['bar']:7.2f}")
    for r in RIVALS:
        c = rc[r]
        print(f"{RIVAL_NAME[r]:12s} {R[r].mean():7.2f} {R[r].count():3d} {rk6[r]:7.2f} {c['diff']:+8.2f} "
              f"{c['W']:>2d}/{c['T']}/{c['L']:<2d}  {c['p']:8.4f} {adj[r]:8.4f}")
    print(f"Friedman p (21 common data sets) = {friedman(R.loc[common]):.2g}")
    for r in RIVALS:
        print(f"  {RIVAL_NAME[r]:12s} - CatBoost: {fmt(compare(R[r], X.catboost))}")
    J = R.loc[common].join(X.loc[common, TAB])
    print("  joint ranks of 12 methods (21 data sets):", avg_ranks(J).sort_values().round(2).to_dict())
    print(R.round(1).to_string())
    save(R, "table7_per_dataset.csv")

    section("Table 8: competing encodings by number of features")
    d_feat = meta.n_features
    lo_ = [k for k in R.index if d_feat[k] <= 6]
    hi_ = [k for k in R.index if d_feat[k] > 6]
    print(f"  d <= 6: {lo_};  bar mean {R.loc[lo_, 'bar'].mean():.1f}")
    ph = {}
    for r in RIVALS:
        ph[r] = compare(R.loc[hi_, "bar"], R.loc[hi_, r])
    adj = dict(zip(RIVALS, holm([ph[r]["p"] for r in RIVALS])))
    for r in RIVALS:
        dl = (R.loc[lo_, "bar"] - R.loc[lo_, r]).mean()
        c = ph[r]
        print(f"  {RIVAL_NAME[r]:12s} d<=6: {R.loc[lo_, r].mean():5.1f} (diff {dl:+6.2f})   d>6: {R.loc[hi_, r].mean():5.1f} "
              f"diff {c['diff']:+6.2f}  {c['W']}/{c['T']}/{c['L']} (n={c['n']})  p(Holm) {adj[r]:.3f}")

    # ---------------- Table 9: equivalence
    section("Table 9: practical equivalence (margin +-1 point; TOST and Bayesian signed-rank test)")
    pairs = [("cnn", m, X) for m in ["catboost", "lgbm", "rf", "xgb", "mlp", "lr", "tabpfn"]] + \
            [("bar", r, R) for r in RIVALS]
    out = []
    for A, B, D in pairs:
        for alt, data in (("23", D), ("excl. SECOM, Mushroom", D.drop(["secom", "mushroom"]))):
            dd = (data[A] - data[B]).dropna()
            for margin in (1.0, 0.5):
                m_, ci, pt, pw = tost(dd, margin)
                row = dict(pair=f"{A} - {B}", set=alt, margin=margin, n=len(dd), diff=m_, ci90_lo=ci[0], ci90_hi=ci[1],
                           tost_t=pt, tost_w=pw)
                if not a.no_bayes:
                    pl, pr, pg = bayes(data.loc[dd.index, A], data.loc[dd.index, B], margin)
                    row.update(P_ours_better=pl, P_equivalent=pr, P_comparator_better=pg)
                out.append(row)
    E = pd.DataFrame(out)
    print(E[(E.margin == 1.0) & (E.set == "23")].round(4).to_string(index=False))
    print("\nsensitivity (margin 0.5, and without SECOM and Mushroom):")
    print(E[(E.margin == 0.5) & (E.set == "23") | (E.margin == 1.0) & (E.set != "23")].round(4).to_string(index=False))
    save(E, "table9_equivalence.csv")

    # ---------------- IV-D: data set characteristics
    section("Section IV-D / Fig. 4: differences vs data set characteristics (22 data sets, SECOM excluded)")
    C = pd.DataFrame(index=X.index)
    for k in X.index:
        y = labels(k); cnt = np.bincount(y)
        C.loc[k, "n"] = len(y); C.loc[k, "K"] = len(cnt); C.loc[k, "imbalance"] = cnt.max() / cnt.min()
    C["d"] = meta.n_features; C["d_over_n"] = C.d / C.n; C["n_per_class"] = C.n / C.K
    C["cat_share"] = meta.n_categorical / meta.n_features
    C["type"] = meta.type
    C["cnn_minus_catboost"] = X.cnn - X.catboost
    C["cnn_minus_best_tree"] = X.cnn - X[["catboost", "xgb", "lgbm", "rf"]].max(1)
    C["tabpfn_minus_cnn"] = X.tabpfn - X.cnn
    Z = C.drop("secom")
    feats = ["n", "d", "d_over_n", "K", "n_per_class", "imbalance", "cat_share"]
    for f in ("cnn_minus_catboost", "cnn_minus_best_tree", "tabpfn_minus_cnn"):
        res = [spearmanr(Z[f], Z[o]) for o in feats]
        ps = [r.pvalue for r in res]
        print(f"  {f}: " + ", ".join(f"{o} rho={r.statistic:+.2f} (p={r.pvalue:.3f})" for o, r in zip(feats, res)) +
              f";  smallest Holm-adjusted p = {min(holm(ps)):.4f}")
    cat = Z.type.isin(["Categorical", "Mixed"])                 # Table 2, column "Type"
    print(f"  CNN - CatBoost: categorical/mixed ({cat.sum()}) {Z.loc[cat, 'cnn_minus_catboost'].mean():+.2f}, numerical "
          f"({(~cat).sum()}) {Z.loc[~cat, 'cnn_minus_catboost'].mean():+.2f}, Mann-Whitney p = "
          f"{mannwhitneyu(Z.loc[cat, 'cnn_minus_catboost'], Z.loc[~cat, 'cnn_minus_catboost']).pvalue:.2f}")
    print("  CNN - CatBoost, largest and smallest:", Z.cnn_minus_catboost.sort_values().round(1).to_dict())
    save(C, "characteristics.csv")

    # ---------------- Section III-C / IV-E: fold-wise preprocessing
    section("Preprocessing sensitivity: fold-wise (train-only) scaling, imputation and category codes")
    kat, _ = ensembles("archcv_g2d_kat", ref)
    K5 = per_dataset(kat, "top5_macro_f1")
    c = compare(K5, X.cnn)
    m_, ci, pt, pw = tost((K5 - X.cnn).dropna(), 1.0)
    print(f"  fold-wise {K5.mean():.2f} vs main {X.cnn.mean():.2f}: {fmt(c)};  TOST(+-1) p = {pt:.2g}")

    # ---------------- Table 10: tuning budget
    section("Table 10: tuning budget of the tabular methods (10 SSS splits)")
    narrow = tab[tab.split_id.str.startswith("sss-")].groupby(["key", "method"]).macro_f1.mean().unstack() * 100
    wide = read_folder("tabular_wide").groupby(["key", "method"]).macro_f1.mean().unstack() * 100
    for m in ["catboost", "xgb", "lgbm", "mlp", "lr"]:
        d = (wide[m] - narrow[m]).dropna()          # zero differences dropped by scipy (normal approximation)
        print(f"  {TAB_NAME[m]:20s} narrow {narrow[m].mean():6.2f}  extended {wide[m].mean():6.2f}  diff {d.mean():+.2f}  "
              f"gain/loss {(d > 0).sum()}/{(d < 0).sum()}  p = {wilcoxon(d).pvalue:.2f}")

    # ---------------- Table 11: preliminary chart experiments
    section("Table 11: chart type and resolution (three fixed architectures, selection by validation loss, 5 SSS splits)")
    R6 = ["yeast", "raisin", "credit", "early_diabetes", "cmc", "spambase"]

    def pre(folder, variant=None):
        a_ = read_folder(os.path.join("preliminary", folder))
        if variant:
            a_ = a_[a_.variant == variant]
        i = a_.groupby(["key", "split_id"]).val_ce.idxmin()
        return a_.loc[i].set_index(["key", "split_id"]).macro_f1 * 100

    def joined(d17, d6, variant=None):
        s17, s6 = pre(d17, variant), pre(d6, variant)
        s17 = s17[[k not in R6 and sp in [f"sss-r{i}" for i in range(5)] for k, sp in s17.index]]
        s6 = s6[[k in R6 and sp in [f"sss-r{i}" for i in range(5, 10)] for k, sp in s6.index]]
        return pd.concat([s17, s6]).groupby("key").mean()

    bar = joined("scratch", "scratch_r59")
    print(f"  Multicolor bar 64:  {bar.mean():.2f}")
    for nm, s in (("Lollipop 64", joined("scratch_yeni", "scratch_r59_yeni", "lollipop_multi")),
                  ("Polar bar 64", joined("scratch_polar17", "scratch_r59_grafik")),
                  ("Polar bar 128", joined("scratch_polar128", "scratch_r59_polar128"))):
        print(f"  {nm:18s}  {s.mean():.2f}  {fmt(compare(s, bar))}")
    b6 = bar[R6]
    for nm, folder, v in (("Bar 128 (6 sets)", "scratch_r59_bar128", None),
                          ("Correlation-ordered bar (6 sets)", "scratch_r59_siralama", None)):
        s = pre(folder, v).groupby("key").mean()
        d = s - b6[s.index]
        print(f"  {nm:34s} {s.mean():.2f} vs bar {b6.mean():.2f}  p = {wilcoxon(d).pvalue:.2f}")
    w = joined("scratch_yeni", "scratch_r59_yeni", "barwrap_multi")
    d = (w - bar).dropna()
    print(f"  Bars wrapped into rows ({len(d)} sets): mean diff {d.mean():+.2f};", d.round(1).to_dict())


if __name__ == "__main__":
    main()
