
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
import sys
from os.path import join as pjoin

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_similarity
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(ROOT / "SPoSE"))
from rsa import correlate_rsms


rootdir = str(ROOT)
outdir = pjoin(rootdir, "results/RSA_embeddings")
os.makedirs(outdir, exist_ok=True)


def get_dnn_1388(dnn, sel_i):
    keys = list(dnn.keys())
    selected_keys = [keys[i] for i in sel_i]
    selected_arrays = [dnn[key] for key in selected_keys]
    return np.stack(selected_arrays, axis=0)


def get_rsm(x, method="cosine"):
    assert method in ["cosine", "correlation", "euclidean"]

    x = np.array(x, dtype=float)

    if method == "cosine":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return cosine_similarity(x)

    elif method == "correlation":
        x = x - np.mean(x, axis=1, keepdims=True)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return cosine_similarity(x)

    elif method == "euclidean":
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        rdm = squareform(pdist(x, metric="euclidean"))
        return -rdm


def plot_matrix(df, outbase, suffix, cmap, vmin, vmax, annot_fmt, value_for_text_color=None,
                annot_text=None, annot_fontsize=20):
    names = list(df.index)
    n = len(names)

    fig, ax = plt.subplots(figsize=(12, 10) if n > 5 else (10, 8), constrained_layout=True)
    im = ax.imshow(df.values, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    label_fontsize = 20 if n > 5 else 25
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor", fontsize=label_fontsize)
    ax.set_yticklabels(names, fontsize=label_fontsize)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", linestyle="-", linewidth=0.6, alpha=0.3)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n):
        for j in range(n):
            value = df.values[i, j]

            if value_for_text_color == "corr":
                text_color = "black" if value < 0.7 else "white"
            elif value_for_text_color == "p":
                text_color = "white" if value < 0.05 else "black"
            else:
                text_color = "black"

            text = annot_text.values[i, j] if annot_text is not None else format(value, annot_fmt)
            ax.text(j, i, text, ha="center", va="center",
                    color=text_color, fontsize=annot_fontsize)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=14)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)

    fig.savefig(outbase + f"_{suffix}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(outbase + f"_{suffix}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mantel_tests(rsm_dict, model_pairs, n_perm=5000, seed=42):
    """One-sided Mantel permutation tests (H1: r > 0) for RSA correlations.

    For each permutation, the object order of the second RSM of every pair is shuffled
    (rows and columns together), and the RSA correlation is recomputed. Shuffling objects
    keeps the set of off-diagonal values, so each RSM's mean and SD over the upper triangle
    are unchanged and r reduces to a sum of products of pre-standardized values.
    The same permutation is used for all pairs within one iteration.

    Returns
    -------
    observed : (n_pairs,) RSA correlations
    p_values : (n_pairs,) (count(r_perm >= r_obs) + 1) / (n_perm + 1)
    """
    names = list(rsm_dict)
    n = next(iter(rsm_dict.values())).shape[0]
    upper_i, upper_j = np.triu_indices(n, k=1)
    n_entries = len(upper_i)

    # Standardize each RSM over its upper triangle; diagonal set to 0 so that
    # summing over the full (symmetric) matrix counts every object pair twice.
    standardized = {}
    for name in names:
        rsm = np.asarray(rsm_dict[name], dtype=float)
        if not np.allclose(rsm, rsm.T):
            raise ValueError(f"RSM {name} is not symmetric; Mantel shortcut requires symmetry.")
        values = rsm[upper_i, upper_j]
        z = (rsm - values.mean()) / values.std()
        np.fill_diagonal(z, 0.0)
        standardized[name] = z.astype(np.float32)

    def pair_correlation(z_a, z_b):
        return float(np.sum(z_a * z_b, dtype=np.float64) / (2 * n_entries))

    observed = np.array([pair_correlation(standardized[a], standardized[b]) for a, b in model_pairs])
    second_models = sorted({b for a, b in model_pairs})

    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(model_pairs))
    for _ in range(n_perm):
        perm = rng.permutation(n)
        permuted = {name: standardized[name][perm][:, perm] for name in second_models}
        for k, (a, b) in enumerate(model_pairs):
            if pair_correlation(standardized[a], permuted[b]) >= observed[k]:
                exceed[k] += 1

    p_values = (exceed + 1) / (n_perm + 1)
    return observed, p_values


def run_rsa(rsm_dict, suffix="", n_boot=5000, n_perm=5000, seed=42):
    """Run RSA and save correlation matrices, bootstrap 95% CIs, Mantel p-values, and heatmaps.

    Pearson p-values over RSM entries are not used: the ~962k object pairs are not
    independent (each object enters 1387 pairs), which makes those p-values far too small.
    Instead, uncertainty is quantified with a paired object-level bootstrap (objects are
    resampled identically for all RSMs; see bootstrap_pair_correlations), and each
    correlation is tested with a one-sided Mantel permutation test (see mantel_tests),
    Holm-corrected across the unique pairs of this RSA matrix. The smallest attainable
    Mantel p-value is 1 / (n_perm + 1).
    """

    # Sanity check
    rsm_shapes = {name: rsm.shape for name, rsm in rsm_dict.items()}
    if len(set(rsm_shapes.values())) != 1:
        raise ValueError(f"Mismatching RSM shapes: {rsm_shapes}")

    names = list(rsm_dict.keys())
    n = len(names)

    corr_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            corr_mat[i, j] = correlate_rsms(
                rsm_dict[names[i]],
                rsm_dict[names[j]],
                correlation="pearson",
            )

    # Bootstrap 95% percentile CIs for every unique model pair
    model_pairs = [(names[i], names[j]) for i in range(n) for j in range(i + 1, n)]
    observed, boot = bootstrap_pair_correlations(rsm_dict, model_pairs, n_boot=n_boot, seed=seed)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5], axis=0)

    ci_low_mat = np.ones((n, n))
    ci_high_mat = np.ones((n, n))
    for k, (a, b) in enumerate(model_pairs):
        i, j = names.index(a), names.index(b)
        if not np.isclose(observed[k], corr_mat[i, j], atol=1e-8):
            raise ValueError(f"Bootstrap and RSA correlation disagree for {a} vs {b}")
        ci_low_mat[i, j] = ci_low_mat[j, i] = ci_low[k]
        ci_high_mat[i, j] = ci_high_mat[j, i] = ci_high[k]

    # Mantel permutation p-values (one-sided, r > 0), Holm-corrected within this matrix
    mantel_r, p_mantel = mantel_tests(rsm_dict, model_pairs, n_perm=n_perm, seed=seed)
    if not np.allclose(mantel_r, observed, atol=1e-4):
        raise ValueError("Mantel and RSA correlations disagree.")
    p_mantel_holm = multipletests(p_mantel, method="holm")[1]

    p_mantel_mat = np.full((n, n), np.nan)
    p_mantel_holm_mat = np.full((n, n), np.nan)
    for k, (a, b) in enumerate(model_pairs):
        i, j = names.index(a), names.index(b)
        p_mantel_mat[i, j] = p_mantel_mat[j, i] = p_mantel[k]
        p_mantel_holm_mat[i, j] = p_mantel_holm_mat[j, i] = p_mantel_holm[k]

    # Build DataFrames
    corr_df = pd.DataFrame(corr_mat, index=names, columns=names)
    ci_low_df = pd.DataFrame(ci_low_mat, index=names, columns=names)
    ci_high_df = pd.DataFrame(ci_high_mat, index=names, columns=names)
    p_mantel_df = pd.DataFrame(p_mantel_mat, index=names, columns=names)
    p_mantel_holm_df = pd.DataFrame(p_mantel_holm_mat, index=names, columns=names)

    combined_df = pd.concat({
        "correlation": corr_df,
        "ci_low_95": ci_low_df,
        "ci_high_95": ci_high_df,
        "p_mantel": p_mantel_df,
        "p_mantel_holm": p_mantel_holm_df,
    }, axis=1)

    ci_table = pd.DataFrame({
        "model_a": [a for a, b in model_pairs],
        "model_b": [b for a, b in model_pairs],
        "r": observed,
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "ci_excludes_zero": (ci_low > 0) | (ci_high < 0),
        "n_boot": n_boot,
        "p_mantel": p_mantel,
        "p_mantel_holm": p_mantel_holm,
        "p_mantel_min_attainable": 1 / (n_perm + 1),
        "n_perm": n_perm,
    })

    # Original: RSA
    # Filtered: RSA_no_lex_visual
    outbase = pjoin(outdir, f"RSA{suffix}")

    corr_df.to_csv(outbase + "_corr.csv")
    ci_low_df.to_csv(outbase + "_ci_low.csv")
    ci_high_df.to_csv(outbase + "_ci_high.csv")
    p_mantel_df.to_csv(outbase + "_pval_mantel.csv")
    p_mantel_holm_df.to_csv(outbase + "_pval_mantel_holm.csv")
    combined_df.to_csv(outbase + "_combined.csv")
    ci_table.to_csv(outbase + "_bootstrap_ci.csv", index=False)

    plot_matrix(
        df=corr_df,
        outbase=outbase,
        suffix="corr",
        cmap="Reds",
        vmin=0,
        vmax=1,
        annot_fmt=".2f",
        value_for_text_color="corr",
    )

    # Same heatmap, annotated with r and its bootstrap 95% CI
    ci_text = pd.DataFrame(
        [[f"{corr_mat[i, j]:.2f}" if i == j
          else f"{corr_mat[i, j]:.2f}\n[{ci_low_mat[i, j]:.2f}, {ci_high_mat[i, j]:.2f}]" for j in range(n)]
         for i in range(n)],
        index=names, columns=names,
    )
    plot_matrix(
        df=corr_df,
        outbase=outbase,
        suffix="corr_ci",
        cmap="Reds",
        vmin=0,
        vmax=1,
        annot_fmt=".2f",
        value_for_text_color="corr",
        annot_text=ci_text,
        annot_fontsize=8 if n > 5 else 11,
    )

    print(f"Saved RSA results: {outbase}")
    return corr_df, ci_table




def bootstrap_pair_correlations(all_rsms, model_pairs, n_boot=5000, seed=42, batch_size=8):
    """Paired object-level bootstrap of RSA (Pearson) correlations.

    Objects are resampled with replacement, identically for all RSMs. Each unique object
    pair is weighted by how often both of its objects were drawn (pairs of an object with
    its own copy are excluded).

    Returns
    -------
    observed : (n_pairs,) correlations on the original objects
    boot : (n_boot, n_pairs) bootstrap correlations
    """
    names = list(all_rsms)
    n = next(iter(all_rsms.values())).shape[0]

    if not all(rsm.shape == (n, n) for rsm in all_rsms.values()):
        raise ValueError("All RSMs must have the same square shape.")

    name_to_index = {name: i for i, name in enumerate(names)}

    first = np.array([name_to_index[a] for a, b in model_pairs])
    second = np.array([name_to_index[b] for a, b in model_pairs])

    # Extract unique object pairs (exclude the diagonal).
    upper_i, upper_j = np.triu_indices(n, k=1)
    values = np.stack([all_rsms[name][upper_i, upper_j] for name in names])
    n_models = len(names)

    # Precompute moments for efficient weighted Pearson correlations.
    moments = np.concatenate(
        [values, values**2, values[first] * values[second]], axis=0
    )
    del values

    def correlations(counts):
        results = np.empty((len(counts), len(model_pairs)))

        for start in range(0, len(counts), batch_size):
            subset = counts[start:start + batch_size]

            # Object-level bootstrap weights for each unique pair.
            weights = (subset[:, upper_i] * subset[:, upper_j]).astype(float)
            total_weight = weights.sum(axis=1)

            sums = weights @ moments.T
            sums_x = sums[:, :n_models]
            sums_x2 = sums[:, n_models:2 * n_models]
            sums_xy = sums[:, 2 * n_models:]

            variance = sums_x2 - sums_x**2 / total_weight[:, None]
            covariance = (
                sums_xy
                - sums_x[:, first] * sums_x[:, second] / total_weight[:, None]
            )

            results[start:start + len(subset)] = (
                covariance / np.sqrt(variance[:, first] * variance[:, second])
            )

        return results

    # Original RSA correlations.
    observed = correlations(np.ones((1, n), dtype=int))[0]

    # Paired bootstrap: resample objects identically for all RSMs.
    rng = np.random.default_rng(seed)
    boot_counts = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    boot_correlations = correlations(boot_counts)

    return observed, boot_correlations


def bootstrap_rsa_changes(all_rsms, comparisons, n_boot=5000, seed=42, batch_size=8):
    model_pairs = []
    for label, old_a, old_b, new_a, new_b in comparisons:
        model_pairs.extend([(old_a, old_b), (new_a, new_b)])

    observed, boot_correlations = bootstrap_pair_correlations(
        all_rsms, model_pairs, n_boot=n_boot, seed=seed, batch_size=batch_size
    )

    # Change in RSA: filtered minus original.
    boot_delta = boot_correlations[:, 1::2] - boot_correlations[:, ::2]

    # Approximate two-sided bootstrap p-values.
    p_lower = (np.sum(boot_delta <= 0, axis=0) + 1) / (n_boot + 1)
    p_upper = (np.sum(boot_delta >= 0, axis=0) + 1) / (n_boot + 1)
    p_uncorrected = np.minimum(1.0, 2 * np.minimum(p_lower, p_upper))

    # Holm correction across comparisons.
    p_holm = multipletests(p_uncorrected, method="holm")[1]

    # Unadjusted 95% percentile bootstrap confidence intervals.
    ci_low, ci_high = np.percentile(boot_delta, [2.5, 97.5], axis=0)

    results = pd.DataFrame({
        "comparison": [item[0] for item in comparisons],
        "r_original": observed[::2],
        "r_filtered": observed[1::2],
        "delta_r": observed[1::2] - observed[::2],
        "ci_low_95": ci_low,
        "ci_high_95": ci_high,
        "p_uncorrected": p_uncorrected,
        "p_holm": p_holm,
    })

    return results


# ------------------------------------------------------------
# 1) Load original and filtered embeddings
# ------------------------------------------------------------

labels = pd.read_csv(pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv"))
words = labels["word"].tolist()

# Original word and image embeddings
dims_words = np.load(pjoin(rootdir, "results/model_0.007/21/weights_sorted.npy"))
dim_img = np.load(pjoin(rootdir, "results/model_0.006_img/46/weights_sorted.npy"))

# Filtered embeddings
dims_words_filtered = np.load(pjoin(rootdir, "results/weights_word_no_lexical.npy"))
dim_img_filtered = np.load(pjoin(rootdir, "results/weights_image_no_visual.npy"))


# ------------------------------------------------------------
# 2) Load comparison embeddings (same for both analyses)
# ------------------------------------------------------------

# DeConf
sense_dict = joblib.load(
    pjoin(rootdir, "data/senseVec/semantic-embedding_sensevec-augmented-with-wordvec_things_subset1388.pkl")
)
sense = np.stack(list(sense_dict.values()))

# DINOv2
dino_all = joblib.load(
    pjoin(rootdir, "results/cls_last_dinov2_small_things27961.pkl")
)
words_dino = [word[:-4] for word in dino_all.keys()]
i_dino = [i for i, w in enumerate(words_dino) if w in words]
dino = get_dnn_1388(dino_all, i_dino)

# OpenAI image caption embeddings
text = joblib.load(
    pjoin(rootdir, "results/image_description_1854_thing_openAI_embedding.pkl")
)
text_arr = np.stack([text[uid]["embedding"] for uid in words], axis=0)


# ------------------------------------------------------------
# 3) Compute RSMs
# ------------------------------------------------------------

# Original RSMs
word_rsm = get_rsm(dims_words)
img_rsm = get_rsm(dim_img)

# Filtered RSMs
word_rsm_filtered = get_rsm(dims_words_filtered)
img_rsm_filtered = get_rsm(dim_img_filtered)

# Shared comparison RSMs
other_rsms = {
    "DeConf": get_rsm(sense),
    "Caption embedding": get_rsm(text_arr),
    "DINOv2": get_rsm(dino),
}


# ------------------------------------------------------------
# 4) Run RSA with original embeddings
# ------------------------------------------------------------

original_rsms = {
    "Word-derived": word_rsm,
    "Image-derived": img_rsm,
    **other_rsms,
}
corr_original, ci_original = run_rsa(original_rsms)


# ------------------------------------------------------------
# 5) Run RSA with filtered embeddings
# ------------------------------------------------------------

# Include original and filtered versions in a single 7 x 7 RSA matrix.
filtered_rsms = {
    "Word-derived (original)": word_rsm,
    "Image-derived (original)": img_rsm,
    "Word-derived (filtered)": word_rsm_filtered,
    "Image-derived (filtered)": img_rsm_filtered,
    **other_rsms,
}
corr_filtered, ci_filtered = run_rsa(filtered_rsms, suffix="_no_lex_visual")


# ------------------------------------------------------------
# 6) Optional: save difference in RSA correlations
# ------------------------------------------------------------

# Select the filtered models plus unchanged comparison models, then align
# names with the original 5 x 5 RSA matrix before subtraction.
filtered_labels = ["Word-derived (filtered)", "Image-derived (filtered)", *other_rsms]
original_labels = ["Word-derived", "Image-derived", *other_rsms]
corr_filtered_for_difference = corr_filtered.loc[filtered_labels, filtered_labels].copy()
corr_filtered_for_difference.index = original_labels
corr_filtered_for_difference.columns = original_labels
corr_difference = corr_filtered_for_difference - corr_original

corr_difference.to_csv(
    pjoin(outdir, "RSA_compare_norms_no_lex_visual_difference.csv")
)

print("\nOriginal RSA correlations:")
print(corr_original.round(3))
print("\nOriginal RSA correlations with bootstrap 95% CIs:")
print(ci_original.round(3).to_string(index=False))

print("\nFiltered RSA correlations:")
print(corr_filtered.round(3))

print("\nDifference (filtered - original):")
print(corr_difference.round(3))




# ------------------------------------------------------------
# 7) Statistically compare original vs. filtered RSA
# ------------------------------------------------------------

all_rsms = {
    "word": word_rsm,
    "word_filtered": word_rsm_filtered,
    "image": img_rsm,
    "image_filtered": img_rsm_filtered,
    "deconf": other_rsms["DeConf"],
    "caption": other_rsms["Caption embedding"],
    "dino": other_rsms["DINOv2"],
}

comparisons = [
    ("Word vs Image", "word", "image", "word_filtered", "image_filtered"),
    ("Word vs DeConf", "word", "deconf", "word_filtered", "deconf"),
    ("Word vs Caption", "word", "caption", "word_filtered", "caption"),
    ("Word vs DINOv2", "word", "dino", "word_filtered", "dino"),
    ("Image vs DeConf", "image", "deconf", "image_filtered", "deconf"),
    ("Image vs Caption", "image", "caption", "image_filtered", "caption"),
    ("Image vs DINOv2", "image", "dino", "image_filtered", "dino"),
]

rsa_stats = bootstrap_rsa_changes(all_rsms, comparisons, n_boot=5000, seed=42)

rsa_stats.to_csv(
    pjoin(outdir, "RSA_original_vs_filtered_bootstrap.csv"),
    index=False
)

print("\nStatistical comparison of original and filtered RSA:")
print(rsa_stats.round(4).to_string(index=False))