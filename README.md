# Classifying tabular data as images: bar chart encodings, tree-based methods and a tabular foundation model under nested cross-validation

Code, split files, raw results and analysis scripts for the paper

> B. Elmas, "Classifying Tabular Data as Images: Comparing Bar Chart Encodings, Tree-Based Methods, and a Tabular
> Foundation Model Under Nested Cross-Validation," submitted to *IEEE Access*, 2026.

Each tabular record is drawn as a 64 × 64 multicolor bar chart, and the images are classified with small CNNs that are
trained from scratch. The CNN configuration is chosen per data set by nested cross-validation, and the outer test
folds are not used for selection. The CNN ensemble is compared on 23 public data sets with the following methods,
all evaluated on the **same outer test folds**:

- six tabular methods: logistic regression, random forest, XGBoost, LightGBM, CatBoost and MLP;
- the tabular foundation model TabPFN v2;
- five published tabular-to-image encodings: TINTO, IGTD, SuperTML, BarGraph and DeepInsight. Each one goes through
  the same CNN search and selection protocol.

The results reported in Tables 3–11 of the paper can be recomputed from the files in this repository, with no GPU and
in about one minute:

```bash
pip install -r analysis/requirements.txt
# download results_probs.zip from the release v1.0.0 assets and extract it in the repository root
python analysis/reproduce.py
```

The expected output is in [`analysis/expected_output.txt`](analysis/expected_output.txt).

---

## Contents

| Path | What it is |
|---|---|
| `splits/` | The shared split files of the 23 data sets (`<key>.json.gz`) and their summary (`summary.csv`): class labels, row indices of 10 stratified shuffle splits (SSS, 90/10) and 10 × stratified 10-fold cross-validation. All methods use these files. |
| `results/archcv/` | CNN trained from scratch on the multicolor bar chart: one row per (outer fold, configuration). The columns are the outer test metrics and the inner validation loss `val_ce`. 23 data sets × 10 outer folds × 24 configurations. |
| `results/archcv_rakip_<method>/` | The same protocol on the 64 × 64 images of the five competing encodings (`tinto`, `igtd`, `supertml`, `bargraph`, `deepinsight`). SuperTML is not applicable when d > 100, so it covers 21 data sets. |
| `results/archcv_g2d_kat/` | The same protocol with fold-wise preprocessing (sensitivity analysis, Section III-C). |
| `results/tabular/` | The six tabular methods on all 110 splits. The main comparison uses `cv-r0-f0` … `cv-r0-f9`. |
| `results/tabular_wide/` | Extended tuning budget for five tabular methods: 24 candidates and 3-fold inner CV on the 10 SSS splits (Table 10). |
| `results/tabpfn/` | TabPFN v2 with default settings, on the 10 outer folds. |
| `results/preliminary/` | Chart type and resolution experiments (Table 11). |
| `results/probs/<folder>.npz` | Outer test class probabilities of every configuration and fold, plus the test indices, for the folders above (8 files, 139 MB). They are needed to recompute the top-k ensembles. Because of their size they are not in the Git tree: they are attached to release v1.0.0 as `results_probs.zip`, which extracts to `results/probs/`. |
| `analysis/reproduce.py` | Recomputes Tables 3–11, the equivalence tests and the data set characteristics analysis. |
| `*.py` (repository root) | Experiment code (see below). |
| `scripts/` | Commands used for the runs (`run_paper1.sh`, `run_paper1.bat`) and the SLURM chain job used on the TRUBA cluster. |
| `tests/` | Unit tests for chart rendering, splits and preprocessing (`python -m pytest -q tests`). |

The raw data sets are not redistributed. Section [Data](#data) explains how to obtain them.

## Main results (recomputed by `analysis/reproduce.py`)

Mean macro-F1 (%) over 23 data sets on the 10 outer folds of the first cross-validation repetition:

| Method | Macro-F1 | Average rank (7 methods) |
|---|---|---|
| CNN ensemble trained from scratch (top 5 of 24, bar chart) | 84.19 | 3.28 |
| CatBoost | 84.09 | 3.43 |
| XGBoost | 83.39 | 3.48 |
| LightGBM | 83.69 | 3.91 |
| Random forest | 83.66 | 4.11 |
| Logistic regression | 80.03 | 4.52 |
| MLP | 82.49 | 5.26 |
| TabPFN v2 (reference, default settings) | 84.94 | – |

Competing encodings with the same CNN protocol: BarGraph 83.86, IGTD 80.99, DeepInsight 77.74, SuperTML 75.12 (21 data
sets) and TINTO 73.41. The paper gives the statistical tests (Wilcoxon, Holm, Friedman/Nemenyi, TOST and the Bayesian
signed-rank test).

## Protocol in brief

- **Splits** (`make_splits.py`, `splits.py`): generated once from a global seed (`config.BASE_SEED = 2026`) and the
  data set name. Classes with fewer than 10 samples are removed, and data sets with more than 5,000 rows (except the
  first nine) are reduced by stratified subsampling (see `summary.csv`).
- **Preprocessing** (`preprocess.py`): categories are coded as 1..m in alphabetical order, missing values are imputed
  with the median or mode, and features are min-max scaled to [0, 1]. For the image methods these parameters are
  estimated once from all rows without labels (`encode_global`). For the tabular methods and in the fold-wise
  sensitivity analysis they are estimated from the training rows of each fold only (`TabularEncoder`).
- **Bar chart** (`charts.py`, `render.py`): one bar per feature; each feature has a fixed color (golden-ratio hue
  steps in HSV); no axes or labels; 64 × 64 pixels.
- **CNN family and selection** (`arch_search.py`, `arch_cv.py`): L ∈ {3, 4, 5} blocks, base width w ∈ {16, 32},
  kernel k ∈ {3, 5} and dropout p ∈ {0.1, 0.4}, which gives 24 configurations. Each block is k × k conv, BN, ReLU and
  2 × 2 max pooling; the network ends with global average pooling, dropout and a linear layer.
  - For each of the 10 outer folds, the outer training set is split into 3 stratified inner folds, and each
    configuration is trained 3 times.
  - The selection score is the mean inner validation log-loss.
  - The outer test probabilities of a configuration are the mean of its 3 inner models.
  - The main method averages the 5 configurations with the lowest inner loss (15 networks).
- **Tabular methods** (`eval_tabular.py`): 8 sampled configurations per method, selected by log-loss on a fixed inner
  split and refit on the outer training set. `--wide` runs the extended budget (24 candidates, 3-fold inner CV).
- **TabPFN** (`tabpfn_hazirla.py`, `eval_tabpfn.py`): tabpfn 10.3.0 with the model version set to v2 and default
  inference settings, run in a separate environment. The input coding is the same as for the tabular methods.
- **Competing encodings** (`rivals.py`): TINTOlib 1.4.0 with the study's baseline settings, resized to 64 × 64 and
  passed to `arch_cv.py --img-dir rival_img64`. The CNN search, inner folds and seeds are the same as for the bar
  chart.

The seeds of every network are derived from the data set name, fold and inner fold (`loaders.seed_for`), so a rerun
uses the same initializations. GPU training is not bit-for-bit deterministic. A rerun therefore reproduces the protocol
and the stored results up to small numerical differences; it does not reproduce them to the last digit.

## Data

Seventeen data sets are downloaded automatically from the UCI Machine Learning Repository with `ucimlrepo` on the
first run and cached in `cache/`: Dry Bean, Early Stage Diabetes Risk, Mushroom, Iris, Wine, Breast Cancer Wisconsin
(Original), Statlog German Credit, Heart Disease, Credit Approval, Spambase, SECOM, Adult, Contraceptive Method Choice,
Dermatology, Libras Movement, Car Evaluation and Yeast. The UCI identifiers are in `registry.py`.

The other six are read from local files. Put the unzipped folders under one directory and point the environment
variable `TABIMG_DATA` to it:

- `durum_wheat`: `Durum_Wheat_Dataset/Dataset3-Durum Wheat Features/Durum Wheat Features.xlsx`
  (Kaya and Saritas, *Comput. Electron. Agric.* 166, 2019)
- `human_stress`: `Human Stress Detection/Stress-Lysis.csv`
  (Rachakonda et al., *IEEE Trans. Consum. Electron.* 65(4), 2019)
- `pistachio`: `Pistachio_Image_Dataset/Pistachio_28_Features_Dataset/Pistachio_28_Features_Dataset.xlsx`
  (Ozkan, Koklu and Saracoglu, *Prog. Nutr.* 23(2), 2021)
- `pumpkin`: `Pumpkin_Seeds_Dataset/Pumpkin_Seeds_Dataset.xlsx`
  (Koklu, Sarigil and Ozbek, *Genet. Resour. Crop Evol.* 68, 2021)
- `raisin`: `Raisin_Dataset/Raisin_Dataset.xlsx`
  (Cinar, Koklu and Tasdemir, *Gazi J. Eng. Sci.* 6(3), 2020)
- `rice`: `Rice_Dataset_Commeo_and_Osmancik/Rice_Cammeo_Osmancik.xlsx`
  (Cinar and Koklu, *IJISAE* 7(3), 2019)

Pistachio, Pumpkin Seeds, Raisin and Rice are distributed on the authors' dataset page
(https://www.muratkoklu.com/datasets/). The full references of all 23 data sets are in Table 2 of the paper.
`python inspect_local.py` lists what it finds under `TABIMG_DATA`.

## Environments

| Step | Environment | File |
|---|---|---|
| Splits, tabular methods, CNNs, competing encodings, TabPFN input files | Python 3.11, PyTorch 2.11 (CUDA 12.8), scikit-learn 1.9.1, TINTOlib 1.4.0 | `requirements.txt` |
| TabPFN v2 (`eval_tabpfn.py`) | separate environment, tabpfn 10.3.0, tabpfn-extensions 0.6.3 | `requirements-tabpfn.txt` |
| Tables and tests of the paper (`analysis/reproduce.py`) | any recent Python; CPU is sufficient | `analysis/requirements.txt` |

## Re-running the experiments

Install PyTorch with CUDA from https://pytorch.org first, then:

```bash
pip install -r requirements.txt
export TABIMG_DATA=/path/to/local/datasets        # Windows: set "TABIMG_DATA=C:\path\to\local\datasets"
```

The steps below are also listed in `scripts/run_paper1.sh` and `scripts/run_paper1.bat`. All outputs are written to
`results/<name>/`. Every step can be interrupted and resumed with the same command, because finished units are
skipped.

```bash
python make_splits.py                       # splits/  (already included in the repository)
python eval_tabular.py --jobs 12            # results/tabular        (Table 3)
python eval_tabular.py --wide --methods lr,xgb,lgbm,catboost,mlp --jobs 12   # results/tabular_wide (Table 10)
python arch_cv.py --keys <comma-separated keys> --out archcv                  # results/archcv (Tables 3-5)
python etiket_disa_aktar.py --keys <keys>   # stores y.npy next to the probabilities
python rivals.py                            # rival_img64/ (TINTOlib 1.4.0)
python arch_cv.py --keys <keys> --variant tinto --img-dir rival_img64 --out archcv_rakip_tinto   # and igtd, ... (Tables 6-9)
python g2d_goruntu.py                       # g2d_img64/: images with fold-wise preprocessing
python arch_cv.py --keys <keys> --variant bar_multi --img-dir g2d_img64 --olcek kat --out archcv_g2d_kat
```

TabPFN runs in a separate environment (`pip install -r requirements-tabpfn.txt`):

```bash
python tabpfn_hazirla.py                    # run in the main environment; writes tabpfn_girdi/
python eval_tabpfn.py --surum v2            # run in the TabPFN environment; writes results/tabpfn
```

Options of `arch_cv.py`:
- `--img-dir DIR`: read precomputed images from `DIR/<key>/<variant>.npz` (uint8 [n, 64, 64, 3]).
- `--olcek kat`: read one image file per outer fold (`<variant>__cv-r0-fX.npz`).
- `--folds 0-4`: run only these outer folds.
- `--list-file F`: read the data set keys from a file.
- `--sure-siniri SEC`: stop cleanly before the time limit of a cluster job.

`scripts/slurm/` contains the self-resubmitting SLURM job and the argument files used for the runs on the cluster.

The commands of the preliminary chart experiments (`scratch_cnn.py`, Table 11) are listed in `scripts/run_paper1.sh`.
For the six data sets on which the bar chart fell furthest behind the tabular methods (CMC, Credit approval, Early
diabetes, Raisin, Spambase, Yeast), these experiments used SSS splits 5–9 (`--first 5`). The other 17 data sets used
splits 0–4.

## Hardware and software

The bar chart CNNs, the tabular methods and TabPFN were run on a laptop with an NVIDIA GeForce RTX 3080 Ti Laptop GPU
(16 GB), using the following software:
- Python 3.11, PyTorch 2.11 (CUDA 12.8)
- scikit-learn 1.9.1, XGBoost 3.2.0, LightGBM 4.7.0, CatBoost 1.2.10
- NumPy 2.4.6, pandas 3.1.0, Pillow 13.0.0, Matplotlib 3.11.2

The competing encodings were run on the TÜBİTAK ULAKBİM TRUBA cluster (Tesla V100/P100; PyTorch 2.5.1, CUDA 12.1). The
versions are pinned in `requirements.txt` and `requirements-tabpfn.txt`.

## Notes

- `results/*/*.csv` are the files written by the experiment scripts, unchanged. They include a `seconds` column, which is
  the wall-clock time of each unit.
- In `results/probs/<folder>.npz`, array `<key>__cv-r0-fX__<cfg>` holds the outer test probabilities of
  configuration `<cfg>` in fold X of data set `<key>`, and `<key>__cv-r0-fX__test_idx` holds the row indices of that
  test fold (float32, as written by the experiment scripts).
- `rivals.py` is the image-generation part of the script used in the study. A second, unrelated feature-extraction step
  was removed, and its 64 × 64 output was checked to be byte-identical to the original.
- Inline comments, some command-line option names and console messages in the source code are in Turkish, the
  author's working language. The README and the analysis script are in English.

## Licence

Code: MIT (`LICENSE`). Split files, result tables and class probabilities: CC BY 4.0 (`LICENSE-data.md`).
The 23 data sets remain subject to the terms of their original sources and are not redistributed. TINTOlib, TabPFN
and the TabPFN weights are subject to their own licences.

## Citation

See `CITATION.cff`. Please cite the paper (the full reference will be added after publication) and, where relevant,
the TINTOlib, TabPFN and data set references listed in the paper.
