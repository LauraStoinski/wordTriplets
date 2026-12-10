
"""
Remove all lexical-form or visual characteristics related dimensions.
Used for control analsis in SI_Fig7
"""


from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import numpy as np
import pandas as pd
from os.path import join as pjoin
import os

rootdir = str(ROOT)
outdir = pjoin(rootdir, "data")
os.makedirs(outdir, exist_ok=True)

w21 = np.load(pjoin(rootdir, "data/results/model_0.007/21/weights_sorted.npy"))
i46 = np.load(pjoin(rootdir, "data/results/model_0.006_img/46/weights_sorted.npy"))

info_i46 = pd.read_csv(pjoin(rootdir, "data/results/dim_labels_hannes_gpt.006_model46_edit.csv"))


lexical_dims = ["d8", "d10", "d19", "d25", "d28", "d32"]
w21_exclude = [int(d.replace("d", "")) - 1 for d in lexical_dims]

visual_dims = info_i46.loc[info_i46["type"] == 2, "dim"].tolist()
i46_exclude = [int(d.replace("d", "")) - 1 for d in visual_dims]

w21_filtered = np.delete(w21, w21_exclude, axis=1)
i46_filtered = np.delete(i46, i46_exclude, axis=1)

assert w21_filtered.shape[1] == w21.shape[1]  - len(lexical_dims)
assert i46_filtered.shape[1] == i46.shape[1] - len(visual_dims )

np.save(pjoin(outdir, "weights_word_no_lexical.npy"), w21_filtered)
np.save(pjoin(outdir, "weights_image_no_visual.npy"), i46_filtered)
