#!/bin/bash
# Commands used for the experiments of the paper (run from the repository root).
# Every command can be interrupted and restarted with the same arguments: finished units are skipped.
# Local data sets: export TABIMG_DATA=/path/to/local/datasets (see README.md, section Data).
set -e
ALL=adult,bcw,car,cmc,credit,dermatology,dry_bean,durum_wheat,early_diabetes,german,heart,human_stress,iris,libras,mushroom,pistachio,pumpkin,raisin,rice,secom,spambase,wine,yeast
R6=early_diabetes,raisin,credit,cmc,yeast,spambase
R17=heart,iris,wine,bcw,dermatology,libras,german,secom,pistachio,pumpkin,rice,human_stress,car,adult,mushroom,durum_wheat,dry_bean

# 0) Shared splits (already included in splits/)
python make_splits.py

# 1) Tabular methods: main budget on all 110 splits (Table 3) and extended budget on the 10 SSS splits (Table 10)
python eval_tabular.py --jobs 12
python eval_tabular.py --wide --methods lr,xgb,lgbm,catboost,mlp --jobs 12

# 2) Preliminary chart type and resolution experiments (Table 11): three fixed architectures, five SSS splits;
#    the six data sets in R6 use SSS splits 5-9 (--first 5), the other 17 use splits 0-4.
A="--aug none --archs 3x32,4x16,4x32 --splits 5"
python scratch_cnn.py --keys $ALL --variants bar_multi $A --first 0 --out scratch
python scratch_cnn.py --keys $R6 --variants bar_multi $A --first 5 --out scratch_r59
python scratch_cnn.py --keys $R17 --variants lollipop_multi $A --first 0 --out scratch_yeni
python scratch_cnn.py --keys $R6 --variants lollipop_multi $A --first 5 --out scratch_r59_yeni
python scratch_cnn.py --keys dermatology,libras,secom,pistachio,mushroom,durum_wheat --variants barwrap_multi $A --first 0 --out scratch_yeni
python scratch_cnn.py --keys spambase --variants barwrap_multi $A --first 5 --out scratch_r59_yeni
python scratch_cnn.py --keys $R17 --variants polar_bar_multi $A --first 0 --out scratch_polar17
python scratch_cnn.py --keys $R6 --variants polar_bar_multi $A --first 5 --out scratch_r59_grafik
python scratch_cnn.py --keys $R17 --variants polar_bar_multi --size 128 $A --first 0 --out scratch_polar128
python scratch_cnn.py --keys $R6 --variants polar_bar_multi --size 128 $A --first 5 --out scratch_r59_polar128
python scratch_cnn.py --keys $R6 --variants bar_multi --size 128 $A --first 5 --out scratch_r59_bar128
python scratch_cnn.py --keys $R6 --variants barord_multi $A --first 5 --out scratch_r59_siralama
# (the analysis script expects these folders under results/preliminary/)

# 3) CNN trained from scratch on the multicolor bar chart: 24 configurations, nested CV (Tables 3-5, 9)
python arch_cv.py --keys $ALL --out archcv
python etiket_disa_aktar.py --keys $ALL

# 4) Competing encodings: 64x64 images with TINTOlib, then the same CNN protocol (Tables 6-9)
python rivals.py
for M in tinto igtd supertml bargraph deepinsight; do
  python arch_cv.py --keys $ALL --variant $M --img-dir rival_img64 --out archcv_rakip_$M
done

# 5) Sensitivity: preprocessing learned from the training rows of each outer fold only (Section III-C)
python g2d_goruntu.py
python arch_cv.py --keys $ALL --variant bar_multi --img-dir g2d_img64 --olcek kat --out archcv_g2d_kat

# 6) TabPFN v2 (default settings): input files here, evaluation in the separate TabPFN environment
python tabpfn_hazirla.py
# (TabPFN environment)  python eval_tabpfn.py --surum v2

# 7) Tables and tests of the paper
python analysis/reproduce.py
