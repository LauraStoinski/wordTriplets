# SPoSE Model can be downloaded from https://github.com/ViCCo-Group/SPoSE
#
# The same procedure was used for
#   (1) the lambda search (5 seeds per lambda, trained on 95% / evaluated on 5% of the triplets),
#   (2) the final word-derived model  (lambda = 0.007, 72 seeds, 90/10 split),
#   (3) the final image-derived model (lambda = 0.006, 72 seeds, 90/10 split).
# The train/test splits (train95, train90) are created by Fig1_prepro_triplets.py.
# By default, the script trains the final word-derived model (2). For (1) or (3), comment in
# the respective block below.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import subprocess
import os
import numpy as np


# -----------------------------
# Paths
# -----------------------------
rootdir = str(ROOT)
spose_train_script = os.path.join(rootdir, "SPoSE/train.py")
results_root = os.path.join(rootdir, "results")  # outputs go to results_root/<model_name>/<seed>


# -----------------------------
# (2) Final word-derived model (default)
# -----------------------------
triplets_dir = os.path.join(rootdir, "data/triplets/train90")  # training triplets
seeds = list(range(1, 73))
lamdas = [0.007]
model_name = "model_{lamda}"  # -> results/model_0.007/<seed>


# -----------------------------
# (3) Final image-derived model
# -----------------------------
# 0.005 was a little better, but we wanted a similar dimensionality as the original
# image-derived model (Hebart et al., 2020) and the word-derived model
# triplets_dir = os.path.join(rootdir, "data/triplets_img/train90")
# seeds = list(range(1, 73))
# lamdas = [0.006]
# model_name = "model_{lamda}_img"  # -> results/model_0.006_img/<seed>


# -----------------------------
# (1) Lambda search: 5 seeds per lambda, 95% train / 5% test
# -----------------------------
# seeds = list(range(1, 6))
#
# Word triplets
# triplets_dir = os.path.join(rootdir, "data/triplets/train95")
# lamdas = np.arange(0.002, 0.01, 0.001)     # first run
# lamdas = np.arange(0.0065, 0.008, 0.0005)  # second run (finer grid around the best lambda)
# model_name = "spose_find_lamda/{lamda}"  # -> results/spose_find_lamda/<lambda>/<seed>
#
# Image triplets
# triplets_dir = os.path.join(rootdir, "data/triplets_img/train95")
# lamdas = np.arange(0.002, 0.011, 0.001)
# model_name = "spose_find_lamda_img_model/{lamda}"  # -> results/spose_find_lamda_img_model/<lambda>/<seed>


for rnd_seed in seeds:
    for lamda in lamdas:
        outdir = os.path.join(results_root, model_name.format(lamda=lamda), str(rnd_seed))
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        cmd = (
            f"python {spose_train_script} --task odd_one_out --modality behavioral/ --triplets_dir "
            f"{triplets_dir} --results_dir {outdir} "
            f"--learning_rate 0.001 --lmbda {lamda} --embed_dim 90 --batch_size 100 --epochs 500 "
            f"--window_size 100 --device cpu --rnd_seed {rnd_seed} --steps 100 --early_stopping"
        )
        subprocess.run(cmd, shell=True)


# The best model seed can then be identified using:
## from utils import find_best_model_seed
## outpath = os.path.join(results_root, f"model_{lamda}", "dim_reliability_per_seed.pkl")
## find_best_model_seed(outdir, outpath)
