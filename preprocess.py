"""Her katmanda YALNIZCA eğitim verisiyle fit edilen ön işleme (sızıntı yok).

- Kategorik sütunlar: eğitimde görülen kategoriler sıralanıp 1..n kodlanır (görülmeyen: 0)
- Eksik değerler: sayısalda eğitim medyanı, kategorikte eğitim modu
- Min-max ölçekleme eğitim aralığıyla yapılır, test değerleri [0,1] aralığına kırpılır
"""
import numpy as np
import pandas as pd


class TabularEncoder:
    def __init__(self, categorical=None):
        self.categorical = categorical  # None: dtype'tan çıkar

    def fit(self, X: pd.DataFrame):
        self.cols_ = list(X.columns)
        if self.categorical is None:
            self.cat_ = [c for c in X.columns
                         if pd.api.types.is_bool_dtype(X[c]) or not pd.api.types.is_numeric_dtype(X[c])]
        else:
            self.cat_ = list(self.categorical)
        self.num_ = [c for c in self.cols_ if c not in self.cat_]
        self.maps_, self.mode_ = {}, {}
        for c in self.cat_:
            col = X[c].astype(str).where(X[c].notna())
            cats = sorted(col.dropna().unique().tolist())
            self.maps_[c] = {v: i + 1 for i, v in enumerate(cats)}
            self.mode_[c] = col.mode().iloc[0] if col.notna().any() else None
        self.median_ = {c: pd.to_numeric(X[c], errors="coerce").median() for c in self.num_}
        Z = self._encode(X)
        self.min_ = Z.min(axis=0)
        self.rng_ = np.where(Z.max(axis=0) - self.min_ == 0, 1.0, Z.max(axis=0) - self.min_)
        return self

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        out = []
        for c in self.cols_:
            if c in self.cat_:
                col = X[c].astype(str).where(X[c].notna())
                col = col.fillna(self.mode_[c])
                out.append(col.map(self.maps_[c]).fillna(0).astype(float).values)
            else:
                col = pd.to_numeric(X[c], errors="coerce").fillna(self.median_[c])
                out.append(col.astype(float).values)
        return np.column_stack(out)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = (self._encode(X) - self.min_) / self.rng_
        return np.clip(Z, 0.0, 1.0).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def encode_global(X: pd.DataFrame) -> np.ndarray:
    """Ana deneyler için (seçenek A): min-max aralığı ve kodlama etiket KULLANILMADAN tüm satırlardan
    bir kez hesaplanır; görüntüler tüm bölmelerde aynıdır. Kat-bazlı sürüm (TabularEncoder'ı
    eğitim satırlarıyla fit etmek) yalnızca küçük veri setlerinde duyarlılık analizi içindir."""
    return TabularEncoder().fit_transform(X)
