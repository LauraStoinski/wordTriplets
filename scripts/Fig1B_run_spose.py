# SPoSE Model can be downloaded from https://github.com/ViCCo-Group/SPoSE
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import subprocess
import os


# -----------------------------
# Paths
# -----------------------------
rootdir = str(ROOT)
spose_train_script = os.path.join(rootdir, "SPoSE/train.py")  
triplets_dir = os.path.join(rootdir, "data/triplets/train90") # training triplets 
results_root = os.path.join(rootdir, "results")  # outputs go to results_root/model_<lamda>/<seed>


seeds = list(range(1, 73))
lamda = 0.007


for rnd_seed in seeds:
    outdir = os.path.join(results_root, f"model_{lamda}", str(rnd_seed))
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