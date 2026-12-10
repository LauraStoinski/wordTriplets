"""
Correlate the measured similarities of 60 words with the ones predicted
by the word-derived embedding.

1. Compute the measured RSM from the 60 fully sampled triplet combinations
   (similarity of a pair = how often it was kept together / how often it
   co-occurred in a triplet).
2. Compute the RSM predicted by the learned word embedding
   (adapted from Martin's Matlab code; same results as rsa.py of spose).
3. Correlate them and plot.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
import pickle
from os.path import join as pjoin

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.stats import pearsonr

from utils import compare_true_predicted_rdm, plot_similarity

# =============================================================================
# Parameters
# =============================================================================
rootdir = str(ROOT)
triplet_file = pjoin(rootdir, "experiments/triplet_collection/2_wordTriplets_60x60_clean.csv")
labels_int_file = pjoin(rootdir, "experiments/2_wordTriplets_60x60_labels_integers.csv")
true_rdm60_file = pjoin(rootdir, "data/results/triplets_60x60_rsm_measured_martin_code.pkl")
words60_file = pjoin(rootdir, "data/results/triplets_60x60_rsm_measured_labels.pkl")
embedding_file = pjoin(rootdir, "data/results/model_0.007/21/weights_sorted.npy")
words_file = pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv")
plot_dir = pjoin(rootdir, "results/rsm_plots")

NO_TXT = False  # True = exclude the lexical-semantic (text) dimensions
N_WORDS = 60

os.makedirs(plot_dir, exist_ok=True)

# =============================================================================
# 1. Compute the measured RSM
# =============================================================================
# Load triplet data; choice "link1/2/3" -> integer 1-3
RDM60_triplet = pd.read_csv(triplet_file)
RDM60_triplet["choice"] = RDM60_triplet["choice"].str.replace("link", "").astype(int)

# Get the 60 unique words and assign integers 1-60.
# NOTE: these differ from the integers used for all 1388 words.
unique_strings = pd.unique(RDM60_triplet[["word1", "word2", "word3"]].values.ravel()).tolist()
assert len(unique_strings) == N_WORDS
words_data = pd.DataFrame({"word": unique_strings, "integer": np.arange(1, N_WORDS + 1)})
words_data.to_csv(labels_int_file, index=False)

word_to_int = dict(zip(words_data["word"], words_data["integer"]))
triplets = RDM60_triplet[["word1", "word2", "word3"]].replace(word_to_int).to_numpy(dtype=int) - 1  # 0-based
choices = RDM60_triplet["choice"].to_numpy() - 1                                                  # 0-based

mat = np.zeros((N_WORDS, N_WORDS))  # how often a pair was kept together (not chosen as odd-one-out)
cnt = np.eye(N_WORDS)               # how often a pair co-occurred; eye prevents NaN on the diagonal

for triplet, choice in zip(triplets, choices):
    a, b = triplet[[i for i in range(3) if i != choice]]  # the two words that stayed together
    mat[a, b] += 1
    mat[b, a] += 1
    for i in range(3):
        for j in range(3):
            if i != j:
                cnt[triplet[i], triplet[j]] += 1

final_mat = mat / cnt
np.fill_diagonal(final_mat, 1)

if np.isnan(final_mat).any():
    print("Warning: matrix contains NaN")
if not np.allclose(final_mat, final_mat.T):
    print("Warning: matrix not symmetrical, check!")

# Sort the RSM by hierarchical clustering and save
linkage = sch.linkage(final_mat, method="average")
ordered_indices = sch.dendrogram(linkage, no_plot=True)["leaves"][::-1]

true_rdm60 = final_mat[np.ix_(ordered_indices, ordered_indices)]
words60 = [unique_strings[i] for i in ordered_indices]

with open(true_rdm60_file, "wb") as f:
    pickle.dump(true_rdm60, f)
with open(words60_file, "wb") as f:
    pickle.dump(words60, f)

# =============================================================================
# 2. Compute the predicted RSM (same word order as the measured RSM)
# =============================================================================
spose_sim60, r60, r60_ci95_lower, r60_ci95_upper, p_perm = compare_true_predicted_rdm(
    embedding_file, words_file, true_rdm60_file, words60_file, no_txt=NO_TXT)

plot_similarity(true_rdm60, words60, pjoin(plot_dir, "triplets_60x60_measured_martin_code.png"))
plot_similarity(spose_sim60, words60, pjoin(plot_dir, "triplets_60x60_predicted_martin_code.png"))

# =============================================================================
# 3. Correlate and plot: predicted (x) vs. measured (y), upper triangle only
# =============================================================================
triu_i, triu_j = np.triu_indices_from(true_rdm60, k=1)
true_vals = true_rdm60[triu_i, triu_j]
pred_vals = spose_sim60[triu_i, triu_j]

# measured = slope * predicted + intercept
slope, intercept = np.polyfit(pred_vals, true_vals, 1)
r_value, p_value = pearsonr(pred_vals, true_vals)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(pred_vals, true_vals, s=2, color="#1cc20e")
x_line = np.array([pred_vals.min(), pred_vals.max()])
ax.plot(x_line, intercept + slope * x_line, color="black")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlim(0, 1.0)
ax.tick_params(axis="both", which="major", labelsize=24)
# ax.set_xlabel("Predicted similarity", fontsize=16)
# ax.set_ylabel("Measured similarity", fontsize=16)
plt.tight_layout()
plt.savefig(pjoin(rootdir, "results", "triplets_60x60_corr_pred-true.png"), dpi=600, transparent=True)
plt.show()

print(f"slope = {slope:.4f}, intercept = {intercept:.4f}")
print(f"r = {r_value:.4f} (parametric p = {p_value:.3g}; permutation p = {float(p_perm):.3g}), "
      f"95% CI [{r60_ci95_lower:.4f}, {r60_ci95_upper:.4f}]")
