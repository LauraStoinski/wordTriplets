"""
Two-dimensional t-SNE of the 50-dimensional word-derived embedding (Fig. 3A, Supplementary Fig. 5).

t-SNE following Hebart et al. (2020):
- initialization with metric MDS on Euclidean distances in the embedding space
- pairwise affinities from two perplexities (5 and 30), combined into one
  symmetrized joint probability distribution
- 1,000 iterations (learning rate 200, momentum 0.5 -> 0.8 after 20 iterations,
  early exaggeration of 4 for the first 100 iterations)

The t-SNE was run with MDS random states 0-3; the figures show random state 3.

Plots
- Fig. 3A: objects colored by their higher-level category (THINGSplus, Stoinski et al., 2024)
- Supplementary Fig. 5: every object drawn as a rose plot of its dimension loadings
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import ast
import os
from os.path import join as pjoin

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances

# --------------------------------------------------------------------------- #
# Paths and parameters
# --------------------------------------------------------------------------- #
rootdir = str(ROOT)
embedding_file = pjoin(rootdir, "data/results/model_0.007/21/weights_sorted.npy")
words_file = pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv")
dim_labels_file = pjoin(rootdir, "data/results/dim_labels_hannes_gpt.007_model21_edit.csv")
typicality_file = pjoin(rootdir, "data/typicality_objectwise_longFormat.csv")  # category membership
outdir = pjoin(rootdir, "results/tSNE")

MDS_RANDOM_STATE = 3  # random state of the t-SNE shown in the figures
PERPLEXITIES = (5.0, 30.0)
MAX_ITER = 1000

os.makedirs(outdir, exist_ok=True)


# --------------------------------------------------------------------------- #
# t-SNE with dual perplexity and metric MDS initialization
# --------------------------------------------------------------------------- #
def hbeta(D, beta=1.0):
    """Entropy and conditional probabilities of one row for precision beta."""
    P = np.exp(-D * beta)
    sum_P = max(np.sum(P), 1e-12)
    H = np.log(sum_P) + beta * np.sum(D * P) / sum_P
    return H, P / sum_P


def x2p(X, tol=1e-5, perplexity=30.0):
    """Conditional probabilities P(j|i) with the requested perplexity for every row."""
    N = X.shape[0]
    sum_X = np.sum(np.square(X), axis=1)
    dist = np.add(np.add(-2 * np.dot(X, X.T), sum_X).T, sum_X)  # squared Euclidean distances

    P = np.zeros((N, N))
    beta = np.ones(N)
    log_U = np.log(perplexity)

    for i in range(N):
        beta_min, beta_max = -np.inf, np.inf
        mask = np.concatenate((np.r_[0:i], np.r_[i + 1:N]))
        D_i = dist[i, mask]

        H, this_P = hbeta(D_i, beta[i])
        H_diff = H - log_U
        tries = 0
        while np.abs(H_diff) > tol and tries < 50:  # binary search for beta
            if H_diff > 0:
                beta_min = beta[i]
                beta[i] = beta[i] * 2.0 if np.isinf(beta_max) else 0.5 * (beta[i] + beta_max)
            else:
                beta_max = beta[i]
                beta[i] = beta[i] * 0.5 if np.isinf(beta_min) else 0.5 * (beta[i] + beta_min)
            H, this_P = hbeta(D_i, beta[i])
            H_diff = H - log_U
            tries += 1

        P[i, mask] = this_P
    return P


def multiscale_joint_probabilities(X, perplexities=PERPLEXITIES, tol=1e-5):
    """Symmetric joint probabilities, averaged across perplexities."""
    P_list = []
    for perplexity in perplexities:
        P_cond = x2p(X, tol=tol, perplexity=perplexity)
        P_sym = P_cond + P_cond.T
        P_list.append(P_sym / np.sum(P_sym))
    P = np.mean(P_list, axis=0)
    P = P / np.sum(P)
    return np.maximum(P, 1e-12)


def metric_mds_init(X, no_dims=2, random_state=0, max_iter=300, n_init=4):
    """Metric MDS on Euclidean distances in the input space, centered."""
    dist = pairwise_distances(X, metric="euclidean")
    mds = MDS(n_components=no_dims, metric=True, dissimilarity="precomputed",
              random_state=random_state, max_iter=max_iter, n_init=n_init)
    Y0 = mds.fit_transform(dist)
    return Y0 - np.mean(Y0, axis=0, keepdims=True)


def tsne_dual_perplexity_mds(X, no_dims=2, perplexities=PERPLEXITIES, max_iter=MAX_ITER,
                             eta=200.0, initial_momentum=0.5, final_momentum=0.8,
                             min_gain=0.01, early_exaggeration=4.0, stop_lying_iter=100,
                             mds_random_state=0):
    """Map X (objects x dimensions) to no_dims dimensions with t-SNE."""
    X = np.asarray(X, dtype=float)
    N = X.shape[0]
    if max(perplexities) >= N:
        raise ValueError("Each perplexity must be smaller than the number of objects.")

    Y = metric_mds_init(X, no_dims=no_dims, random_state=mds_random_state)
    dY = np.zeros((N, no_dims))
    iY = np.zeros((N, no_dims))
    gains = np.ones((N, no_dims))

    P = multiscale_joint_probabilities(X, perplexities=perplexities)
    P = np.maximum(P * early_exaggeration, 1e-12)

    for it in range(max_iter):
        # Student-t affinities in the low-dimensional space
        sum_Y = np.sum(np.square(Y), axis=1)
        num = 1.0 / (1.0 + np.add(np.add(-2.0 * np.dot(Y, Y.T), sum_Y).T, sum_Y))
        num[np.arange(N), np.arange(N)] = 0.0
        Q = np.maximum(num / np.sum(num), 1e-12)

        # Gradient
        PQ = P - Q
        for i in range(N):
            dY[i, :] = 4.0 * np.sum((PQ[:, i] * num[:, i])[:, None] * (Y[i, :] - Y), axis=0)

        # Update with momentum and adaptive gains
        momentum = initial_momentum if it < 20 else final_momentum
        gains = (gains + 0.2) * ((dY > 0.0) != (iY > 0.0)) + (gains * 0.8) * ((dY > 0.0) == (iY > 0.0))
        gains[gains < min_gain] = min_gain
        iY = momentum * iY - eta * (gains * dY)
        Y = Y + iY
        Y = Y - np.mean(Y, axis=0, keepdims=True)

        if (it + 1) % 100 == 0:
            print(f"Iteration {it + 1}: KL divergence = {np.sum(P * np.log(P / Q)):.4f}")
        if it == stop_lying_iter:
            P = P / early_exaggeration

    return Y


# --------------------------------------------------------------------------- #
# Compute the t-SNE
# --------------------------------------------------------------------------- #
X = np.load(embedding_file)
words = pd.read_csv(words_file)["word"].tolist()
dim_label = pd.read_csv(dim_labels_file)
dim_label["col_d66"] = dim_label["col_d66"].apply(ast.literal_eval)
dim_label["color_rgb"] = dim_label["color_rgb"].apply(ast.literal_eval)

tsne_space = tsne_dual_perplexity_mds(X, no_dims=2, mds_random_state=MDS_RANDOM_STATE)
np.save(pjoin(outdir, f"tsne_embedding_w21_2D_run{MDS_RANDOM_STATE}.npy"), tsne_space)


# --------------------------------------------------------------------------- #
# Fig. 3A: objects colored by higher-level category
# --------------------------------------------------------------------------- #
# Each category is colored like its corresponding word-derived dimension
category_dims = {
    "animal": 3, "arts and crafts supply": 18, "body part": 22, "clothing": 4,
    "container": 21, "drink": 34, "electronic device": 9, "food": 2, "furniture": 7,
    "game": 33, "hardware": 24, "home decor": 30, "musical instrument": 14,
    "part of car": 24, "personal hygiene item": 23, "plant": 5, "scientific equipment": 39,
    "sports equipment": 40, "tool": 1, "toy": 43, "vehicle": 6, "weapon": 16,
}
categories = list(category_dims)
category_colors = {
    cat: dim_label.loc[dim_label["spose50"] == f"d{d}", "color_rgb"].values[0]
    for cat, d in category_dims.items()
}
category_colors["None"] = (0.75, 0.75, 0.75)  # objects in none of the 22 categories

typ = pd.read_csv(typicality_file)
typ = typ[typ["category"].isin(categories)]
merged = pd.DataFrame({"Word": words}).merge(typ[["Word", "category"]], on="Word", how="left")
merged = merged.drop_duplicates(subset="Word", keep="first")  # objects in several categories: first category
merged["category"] = merged["category"].fillna("None")
colors = merged["category"].map(category_colors).tolist()

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(tsne_space[:, 0], tsne_space[:, 1], c=colors, s=5)
handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=category_colors[cat],
                      markersize=5, label=cat) for cat in categories + ["None"]]
ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc="upper left", frameon=False)
ax.set_frame_on(False)
ax.set_xticks([])
ax.set_yticks([])
fig.savefig(pjoin(outdir, f"tSNE_categories_run{MDS_RANDOM_STATE}.png"),
            dpi=600, bbox_inches="tight", transparent=True)
plt.close(fig)


# --------------------------------------------------------------------------- #
# Supplementary Fig. 5: every object as a rose plot of its dimension loadings
# --------------------------------------------------------------------------- #
def plot_rose(ax, center, scores, colors, size_factor=2, linewidth=0.5):
    """One petal per dimension, length proportional to the loading."""
    angles = np.linspace(0, 2 * np.pi, len(scores), endpoint=False)
    for score, angle, color in zip(scores, angles, colors):
        end = (center[0] + size_factor * score * np.cos(angle),
               center[1] + size_factor * score * np.sin(angle))
        ax.plot([center[0], end[0]], [center[1], end[1]], color=color, lw=linewidth)


fig, ax = plt.subplots(figsize=(8, 6))
for idx, center in enumerate(tsne_space):
    plot_rose(ax, center, X[idx, :], dim_label["col_d66"])
ax.set_frame_on(False)
ax.set_xticks([])
ax.set_yticks([])
fig.savefig(pjoin(outdir, f"tSNE_rose_run{MDS_RANDOM_STATE}.png"),
            dpi=600, bbox_inches="tight", transparent=True)
plt.close(fig)
