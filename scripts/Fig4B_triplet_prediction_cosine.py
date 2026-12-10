
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import numpy as np
import pandas as pd
import os
from os.path import join as pjoin
import matplotlib.pyplot as plt
import torch
import joblib
from utils import validate_model, get_dnn_1388


DISTANCE_METRIC = "cosine"
# Noise ceilings (95% CV-jackknife CI of the bias-corrected ceiling, in %), drawn as a gray band.
# From Fig1C_interrater_reliability.py (word: condition-1 trials; image: testset3, 1388 concepts).
NOISE_CEILING = {
    "word": (65.8, 68.5),
    "image": (65.5, 69.6),
}

rootdir = str(ROOT)
outdir = pjoin(rootdir, "results/triplet_prediciton_from_embeddings")
os.makedirs(outdir, exist_ok=True)


def run_prediction(models, datasets, suffix="", reference_results=None):
    """Evaluate models, save accuracies, and plot original or filtering comparisons."""

    results = {dataset: {} for dataset in datasets}

    for name, emb in models.items():
        for dataset, triplets in datasets.items():
            print(f"{name} predicts {dataset} ----------")
            results[dataset][name] = (
                validate_model(emb, triplets, task="odd_one_out", distance_metric=DISTANCE_METRIC) * 100
            )

    results_df = pd.DataFrame(results)
    results_df.to_csv(pjoin(outdir, f"prediction_accuracies{suffix}.csv"))

    original_colors = ["#691109", "#1b67a6", "#c23023", "#93afe6", "#93afe6"]
    filtered_colors = ["#691109", "#c23023", "#1b67a6", "#93afe6"]

    for dataset, accuracies in results.items():
        if reference_results is None:
            # Original figure: five model spaces as before.
            plot_accuracies = accuracies
            colors = original_colors
        else:
            # Filtering figure: place each filtered embedding beside its original.
            # Unchanged computational embeddings are not plotted a second time.
            plot_accuracies = {
                "Word-derived (original)": reference_results.loc["Word-derived", dataset],
                "Word-derived (filtered)": accuracies["Word-derived"],
                "Image-derived (original)": reference_results.loc["Image-derived", dataset],
                "Image-derived (filtered)": accuracies["Image-derived"],
            }
            colors = filtered_colors

        labels = list(plot_accuracies)
        values = list(plot_accuracies.values())

        bar_width = 0.4
        extra_space = 0.2
        x_positions = np.arange(len(labels)) * (bar_width + extra_space)

        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(x_positions, values, color=colors, width=bar_width, edgecolor="none")

        # Labels inside bars; no black reference dots.
        for bar, label in zip(bars, labels):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() / 2,
                label,
                ha="center", va="center",
                rotation=90, color="white", fontsize=20
            )

        ax.set_xticks([])
        ax.set_ylim(0, max(72, max(values) + 5))
        ax.set_yticks(np.arange(0, ax.get_ylim()[1], 5))
        ax.tick_params(axis="y", labelsize=15)
        ax.axhline(y=100 / 3, color="gray", linewidth=2, linestyle="--")
        ax.axhspan(*NOISE_CEILING[dataset.split("_")[0]], color="gray", alpha=0.3, linewidth=0, zorder=0)

        plot_path = pjoin(outdir, f"barplot_single_trial_prediction_{dataset}{suffix}")
        fig.savefig(plot_path + ".png", dpi=600, bbox_inches="tight", transparent=True)
        fig.savefig(plot_path + ".pdf", bbox_inches="tight", transparent=True)
        plt.show()
        plt.close(fig)

    return results_df


# ------------------------------------------------------------
# 1) Load triplets
# ------------------------------------------------------------

labels = pd.read_csv(pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv"))
words = labels["word"].tolist()

w_test = np.loadtxt(pjoin(rootdir, "data/triplets/train90/test_10.txt"), dtype=int)
i_test = np.loadtxt(pjoin(rootdir, "data/triplets_img/train90/test_10.txt"), dtype=int)

w_train = np.loadtxt(pjoin(rootdir, "data/triplets/train90/train_90.txt"), dtype=int)
i_train = np.loadtxt(pjoin(rootdir, "data/triplets_img/train90/train_90.txt"), dtype=int)

datasets = {
    "word_test": w_test,
    "image_test": i_test,
    "word_train": w_train,
    "image_train": i_train,
}


# ------------------------------------------------------------
# 2) Load original and filtered embeddings
# ------------------------------------------------------------

# Original word and image embeddings
dim_words = np.load(pjoin(rootdir, "results/model_0.007/21/weights_sorted.npy"))
dim_img = np.load(pjoin(rootdir, "results/model_0.006_img/46/weights_sorted.npy"))

# Filtered embeddings
dim_words_filtered = np.load(pjoin(rootdir, "results/weights_word_no_lexical.npy"))
dim_img_filtered = np.load(pjoin(rootdir, "results/weights_image_no_visual.npy"))

dw = torch.tensor(dim_words)
dimg = torch.tensor(dim_img)

dw_filtered = torch.tensor(dim_words_filtered)
dimg_filtered = torch.tensor(dim_img_filtered)


# ------------------------------------------------------------
# 3) Load comparison embeddings
# ------------------------------------------------------------

# DeConf
sense_dict = joblib.load(
    pjoin(rootdir, "data/senseVec/semantic-embedding_sensevec-augmented-with-wordvec_things_subset1388.pkl")
)
key_list = list(sense_dict)
deconf = torch.tensor(np.stack([sense_dict[k] for k in key_list], axis=0))

# DINOv2
dino_all = joblib.load(
    pjoin(rootdir, "results/cls_last_dinov2_small_things27961.pkl")
)
words_dino = [word[:-4] for word in dino_all.keys()]
i_dino = [i for i, w in enumerate(words_dino) if w in words]
dino = torch.tensor(get_dnn_1388(dino_all, i_dino))

# OpenAI caption embedding
text_dict = joblib.load(
    pjoin(rootdir, "results/image_description_1854_thing_openAI_embedding.pkl")
)
text_arr = np.stack([text_dict[uid]["embedding"] for uid in words], axis=0)
text = torch.tensor(text_arr)


# ------------------------------------------------------------
# 4) Define original and filtered model sets
# ------------------------------------------------------------

models_original = {
    "Word-derived": dw,
    "Image-derived": dimg,
    "DeConf": deconf,
    "Caption embedding": text,
    "DINOv2": dino,
}

# Recompute only the embeddings affected by dimension filtering.
models_filtered = {
    "Word-derived": dw_filtered,
    "Image-derived": dimg_filtered,
}


# ------------------------------------------------------------
# 5) Run analysis with original embeddings
# ------------------------------------------------------------

results_original = run_prediction(
    models=models_original,
    datasets=datasets,
    suffix="",
)


# ------------------------------------------------------------
# 6) Run analysis with filtered embeddings
# ------------------------------------------------------------


results_filtered = run_prediction(
    models=models_filtered,
    datasets=datasets,
    suffix="_no_lex_visual",
    reference_results=results_original,
)

# ------------------------------------------------------------
# 7) Compare prediction accuracies
# ------------------------------------------------------------

results_difference = results_filtered - results_original.loc[results_filtered.index]

results_difference.to_csv(
    pjoin(outdir, "prediction_accuracies_no_lex_visual_difference.csv")
)

print("\nOriginal prediction accuracies (%):")
print(results_original.round(2))

print("\nFiltered prediction accuracies (%):")
print(results_filtered.round(2))

print("\nDifference in percentage points (filtered - original):")
print(results_difference.round(2))


# ------------------------------------------------------------
# 8) Statistical comparisons of model performances
# ------------------------------------------------------------

from itertools import combinations
from scipy.stats import binom
from scipy.special import logsumexp
from utils import predict_odd_one_out_choice


# ------------------------------------------------------------
# Exact p-values in log space
# ------------------------------------------------------------
# With tens of thousands of discordant trials, many exact p-values are smaller than
# the smallest representable float (~1e-308) and would underflow to 0.0. They are
# therefore computed and Holm-corrected as log10(p), and reported in scientific
# notation from that (e.g. "2.83e-4180").

def exact_mcnemar_log10_p(a_only, n_discordant):
    """log10 of the exact two-sided McNemar p-value (binomial test, p = 0.5).

    Identical to scipy.stats.binomtest(a_only, n_discordant, 0.5).pvalue, but without underflow.
    """
    if n_discordant == 0:
        return 0.0
    k_min = min(a_only, n_discordant - a_only)
    if 2 * k_min == n_discordant:
        return 0.0
    log_p = np.log(2) + logsumexp(binom.logpmf(np.arange(k_min + 1), n_discordant, 0.5))
    return min(0.0, log_p) / np.log(10)


def holm_log10(log10_p):
    """Holm-adjusted p-values, computed on log10(p)."""
    log10_p = np.asarray(log10_p, dtype=float)
    m = len(log10_p)
    order = np.argsort(log10_p)
    adjusted_sorted = np.log10(m - np.arange(m)) + log10_p[order]
    adjusted_sorted = np.minimum(0.0, np.maximum.accumulate(adjusted_sorted))
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted


def format_log10_p(log10_p, digits=3):
    """Format a p-value given as log10(p) in scientific notation, e.g. '2.832e-4180'."""
    exponent = int(np.floor(log10_p))
    mantissa = 10 ** (log10_p - exponent)
    if round(mantissa, digits) >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return f"{mantissa:.{digits}f}e{exponent:+d}"


# ------------------------------------------------------------
# 8.1) Extract trial-wise correctness
# ------------------------------------------------------------

def get_trial_correctness(emb, triplets):
    """
    Extract trial-wise correctness using the same prediction
    function (and DISTANCE_METRIC) as validate_model().

    Returns
    -------
    correct : np.ndarray
        Boolean array indicating correct predictions.
    true_choices : np.ndarray
        Human choices in the original trial order.
    """

    predictions, true_choices = predict_odd_one_out_choice(
        emb, triplets, task="odd_one_out", distance_metric=DISTANCE_METRIC
    )

    predictions = torch.as_tensor(predictions).detach().cpu()
    true_choices = torch.as_tensor(true_choices).detach().cpu()

    if predictions.shape != true_choices.shape:
        raise ValueError("Prediction and choice shapes do not match.")

    if predictions.numel() != len(triplets):
        raise ValueError("Number of predictions does not match number of trials.")

    correct = (predictions == true_choices).reshape(-1).numpy()
    true_choices = true_choices.reshape(-1).numpy()

    return correct, true_choices


# ------------------------------------------------------------
# 8.2) Exact paired McNemar test
# ------------------------------------------------------------

def compare_model_predictions(correct_a, correct_b):
    """
    Compare two models predicting the same trials.

    Uses the exact McNemar test (two-sided binomial test
    on discordant trials).

    Returns accuracy difference in percentage points,
    approximate 95% CI, and p-value.
    """

    correct_a = np.asarray(correct_a, dtype=bool)
    correct_b = np.asarray(correct_b, dtype=bool)

    if correct_a.shape != correct_b.shape:
        raise ValueError("Models must predict the same number of trials.")

    # Trials correctly predicted by only one model
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))

    n_discordant = a_only + b_only

    # Exact McNemar test (log10 p to avoid underflow to 0)
    log10_p = exact_mcnemar_log10_p(a_only, n_discordant)

    # Paired accuracy difference (percentage points)
    trial_diff = correct_a.astype(float) - correct_b.astype(float)

    accuracy_a = 100 * correct_a.mean()
    accuracy_b = 100 * correct_b.mean()
    difference_pp = 100 * trial_diff.mean()

    # Approximate 95% CI for paired accuracy difference
    se = 100 * trial_diff.std(ddof=1) / np.sqrt(len(trial_diff))
    ci_low = difference_pp - 1.96 * se
    ci_high = difference_pp + 1.96 * se

    return {
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,
        "difference_pp": difference_pp,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "n_discordant": n_discordant,
        "log10_p_uncorrected": log10_p,
    }


# ------------------------------------------------------------
# 8.3) Define test datasets and models
# ------------------------------------------------------------

# Only held-out test sets, not training sets
test_datasets = {
    "word_test": w_test,
    "image_test": i_test,
}

# Reuse embeddings already loaded in the original script
all_models = {
    **models_original,
    "Word-derived filtered": dw_filtered,
    "Image-derived filtered": dimg_filtered,
}

original_names = list(models_original.keys())

filtered_names = [
    "Word-derived filtered",
    "Image-derived filtered",
    "DeConf",
    "Caption embedding",
    "DINOv2",
]

# Comparisons are grouped into separate statistical families
comparison_groups = {
    "Original models": list(combinations(original_names, 2)),
    "Filtered models": list(combinations(filtered_names, 2)),
    "Filtering effects": [
        ("Word-derived", "Word-derived filtered"),
        ("Image-derived", "Image-derived filtered"),
    ],
}


# ------------------------------------------------------------
# 8.4) Obtain predictions and run significance tests
# ------------------------------------------------------------

stats_rows = []
accuracy_rows = []

for dataset_name, triplets in test_datasets.items():

    print(f"\n{'=' * 70}")
    print(f"Analyzing {dataset_name}: {len(triplets)} trials")
    print(f"{'=' * 70}")

    correctness = {}
    reference_choices = None

    # Calculate trial-wise correctness for each embedding
    for name, emb in all_models.items():

        correct, true_choices = get_trial_correctness(emb, triplets)

        # Verify that all models predict the same human choices
        if reference_choices is None:
            reference_choices = true_choices
        elif not np.array_equal(reference_choices, true_choices):
            raise ValueError(
                f"Human choice ordering differs for {name} on {dataset_name}"
            )

        correctness[name] = correct

        accuracy = 100 * correct.mean()

        accuracy_rows.append({
            "dataset": dataset_name,
            "model": name,
            "n_trials": len(correct),
            "accuracy": accuracy,
        })

        # Check consistency with the original accuracy results
        if name == "Word-derived filtered":
            expected_accuracy = results_filtered.loc["Word-derived", dataset_name]
        elif name == "Image-derived filtered":
            expected_accuracy = results_filtered.loc["Image-derived", dataset_name]
        else:
            expected_accuracy = results_original.loc[name, dataset_name]

        if not np.isclose(accuracy, expected_accuracy, atol=1e-3):
            raise ValueError(
                f"Accuracy mismatch for {name} on {dataset_name}: "
                f"{accuracy:.4f} vs. {expected_accuracy:.4f}"
            )

        print(f"{name}: {accuracy:.2f}%")

    # Run pairwise comparisons
    for group_name, pairs in comparison_groups.items():

        for model_a, model_b in pairs:

            comparison = compare_model_predictions(
                correctness[model_a], correctness[model_b]
            )

            stats_rows.append({
                "dataset": dataset_name,
                "comparison_group": group_name,
                "model_a": model_a,
                "model_b": model_b,
                "n_trials": len(triplets),
                **comparison,
            })


# ------------------------------------------------------------
# 8.5) Holm correction for multiple comparisons
# ------------------------------------------------------------

stats_df = pd.DataFrame(stats_rows)

# Correct separately for each test set and comparison family (in log10 space)
stats_df["log10_p_holm"] = stats_df.groupby(
    ["dataset", "comparison_group"]
)["log10_p_uncorrected"].transform(holm_log10)

# Exact p-values as text (no underflow); float columns kept for convenience,
# but they read 0.0 wherever p < ~1e-308.
stats_df["p_uncorrected"] = stats_df["log10_p_uncorrected"].map(format_log10_p)
stats_df["p_holm"] = stats_df["log10_p_holm"].map(format_log10_p)
stats_df["p_uncorrected_float"] = 10 ** stats_df["log10_p_uncorrected"]
stats_df["p_holm_float"] = 10 ** stats_df["log10_p_holm"]

stats_df["significant"] = stats_df["log10_p_holm"] < np.log10(0.05)

accuracy_df = pd.DataFrame(accuracy_rows)


# ------------------------------------------------------------
# 8.6) Save statistical results
# ------------------------------------------------------------

stats_df.to_csv(
    pjoin(outdir, "triplet_prediction_model_comparison_mcnemar.csv"),
    index=False
)

accuracy_df.to_csv(
    pjoin(outdir, "triplet_prediction_model_accuracies_trialwise.csv"),
    index=False
)


# ------------------------------------------------------------
# 8.7) Print results separately for each dataset
# ------------------------------------------------------------

display_columns = [
    "model_a",
    "model_b",
    "accuracy_a",
    "accuracy_b",
    "difference_pp",
    "ci_low",
    "ci_high",
    "p_uncorrected",
    "p_holm",
    "significant",
]

for dataset_name in test_datasets:

    for group_name in comparison_groups:

        subset = stats_df[
            (stats_df["dataset"] == dataset_name)
            & (stats_df["comparison_group"] == group_name)
        ]

        print(f"\n{'=' * 70}")
        print(f"{dataset_name} | {group_name}")
        print(f"{'=' * 70}")

        print(
            subset[display_columns].round(4).to_string(index=False)
        )


# ------------------------------------------------------------
# 8.8) Print significant comparisons only
# ------------------------------------------------------------

significant_results = stats_df[stats_df["significant"]]

print("\nSIGNIFICANT PAIRWISE COMPARISONS (Holm-corrected)")

if significant_results.empty:
    print("No significant comparisons.")
else:
    print(
        significant_results[
            ["dataset", "comparison_group", "model_a",
             "model_b", "difference_pp", "p_holm"]
        ].round(4).to_string(index=False)
    )




