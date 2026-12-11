"""
Compute the inter-rater reliability (noise ceiling) from the repeated
odd-one-out "noise-ceiling" triplets.

- For every triplet that was shown to several participants, the most often
  chosen odd-one-out is taken as the "truth".
- The naive noise ceiling is the mean proportion of choices that agree with
  this majority answer:  S_obs = mean_t max_j phat_{t,j}
- Because the max of noisy, finite-sample proportions is biased upwards,
  S_obs overestimates the true ceiling  C = mean_t max_j p_{t,j}.
  We correct this bias with exact multinomial enumeration, following
  bias_correct_noise_ceiling_exact_MH.m:
      p_tilde   = (counts + eps) / (N + K*eps)              (smoothed probs)
      bias_t    = E[max(X)/N | X ~ Mult(N, p_tilde)] - max(p_tilde)
      corr_t    = max(phat_t) - bias_t
      S_corr    = mean_t corr_t
- Uncertainty of S_corr is estimated with
    (a) a parametric bootstrap, as in the MATLAB reference, and
    (b) a cross-validated CI: repeated K-fold delete-a-group jackknife over
        triplets (each fold is left out once, S_corr is recomputed on the
        remaining triplets, and the spread across folds gives the SE).
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
from collections import Counter
from os.path import join as pjoin

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
import torch

from utils import validate_model

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
# Which noise-ceiling data to analyze: "word_triplets" or "image_triplets"
TRIPLET_TYPE = "image_triplets"

rootdir = str(ROOT)
outdir = pjoin(rootdir, "results/prepro")

if TRIPLET_TYPE == "word_triplets":
    # Raw word-triplet data; noise-ceiling trials have condition == 1
    in_file = pjoin(rootdir, "experiments/triplet_collection/2_wordTriplets_main_clean.csv")
    out_prefix = "3_wordTriplets"
    # word-derived model and its held-out test triplets, used for % explainable variance
    model_file = pjoin(rootdir, "results/model_0.007/21/weights_sorted.npy")
    test_file = pjoin(rootdir, "data/triplets/train90/test_10.txt")
elif TRIPLET_TYPE == "image_triplets":
    # Repeated image triplets (testset3), filtered to the 1388 word-triplet concepts by
    # Fig1_prepro_triplets.py. Rows are 1388-indices, odd one out in the last column.
    in_file = pjoin(rootdir, "data/triplets_img/noise_ceiling_1388/testset3.txt")
    labels_file = pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv")
    out_prefix = "3_imageTriplets_testset3"
    # image-derived model and its held-out test triplets, used for % explainable variance
    model_file = pjoin(rootdir, "results/model_0.006_img/46/weights_sorted.npy")
    test_file = pjoin(rootdir, "data/triplets_img/train90/test_10.txt")
else:
    raise ValueError(f"TRIPLET_TYPE must be 'word_triplets' or 'image_triplets', got {TRIPLET_TYPE!r}")

# Held-out single-trial accuracy of the SPoSE model, computed with the dot product as during
# SPoSE training (word-derived: 66.0%, image-derived: 64.5%). Note that Fig4B uses cosine
# similarity instead, which gives slightly different accuracies.
MODEL_ACCURACY = validate_model(
    torch.tensor(np.load(model_file)),
    np.loadtxt(test_file, dtype=int),
    task="odd_one_out",
    distance_metric="dot",
)

EPSILON = 0.5          # additive smoothing for the bias model (0 = none)
N_BOOT = 1000          # parametric bootstrap replicates (0 = skip)
N_FOLDS = 10           # folds for the cross-validated (jackknife) CI
N_CV_REPEATS = 100     # repetitions of the random fold assignment
ALPHA = 0.05           # 1 - confidence level
SEED = 12345
K = 3                  # options per triplet
CHANCE = 1 / K

os.makedirs(outdir, exist_ok=True)
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------------
# Helper functions (bias correction, ported from bias_correct_noise_ceiling_exact_MH.m)
# ----------------------------------------------------------------------------
def enumerate_counts(n, k=K):
    """All non-negative integer count vectors of length k=3 summing to n."""
    if k != 3:
        raise ValueError("enumerate_counts currently supports K=3 only.")
    return np.array([[x1, x2, n - x1 - x2]
                     for x1 in range(n + 1)
                     for x2 in range(n - x1 + 1)], dtype=float)


def multinomial_probs_for_outcomes(outcomes, p):
    """Multinomial probability of each row in `outcomes` under probabilities p."""
    n = outcomes[0].sum()
    logp = gammaln(n + 1) - gammaln(outcomes + 1).sum(axis=1)
    for j, pj in enumerate(p):
        if pj == 0:
            logp[outcomes[:, j] > 0] = -np.inf
        else:
            logp = logp + outcomes[:, j] * np.log(pj)
    probs = np.exp(logp)
    s = probs.sum()
    return probs / s if s > 0 else probs


def emax_multinom_exact(n, p):
    """Exact E[max(X)/n] for X ~ Multinomial(n, p)."""
    outcomes = enumerate_counts(n, len(p))
    probs = multinomial_probs_for_outcomes(outcomes, p)
    return np.sum(outcomes.max(axis=1) / n * probs)


def corrected_ceiling_from_counts(counts, epsilon):
    """Per-triplet and dataset-level exact plug-in bias-corrected ceiling."""
    n_vec = counts.sum(axis=1)
    phat_raw = counts / n_vec[:, None]
    p_tilde = (counts + epsilon) / (n_vec[:, None] + K * epsilon)

    naive_trip = phat_raw.max(axis=1)
    tilde_trip = p_tilde.max(axis=1)
    expected_boot_trip = np.array([emax_multinom_exact(int(n), p)
                                   for n, p in zip(n_vec, p_tilde)])

    bias_trip = expected_boot_trip - tilde_trip
    corr_trip = naive_trip - bias_trip
    corr_trip_chancefloor = np.maximum(corr_trip, CHANCE)

    return dict(
        phat_raw=phat_raw, p_tilde=p_tilde,
        naive_trip=naive_trip, tilde_trip=tilde_trip,
        expected_boot_trip=expected_boot_trip, bias_trip=bias_trip,
        corr_trip=corr_trip, corr_trip_chancefloor=corr_trip_chancefloor,
        S_obs=naive_trip.mean(),
        S_tilde=tilde_trip.mean(),
        S_expected_boot=expected_boot_trip.mean(),
        S_corr=corr_trip.mean(),
        S_corr_chancefloor=corr_trip_chancefloor.mean(),
    )


def corrected_values_for_outcomes(outcomes, epsilon):
    """Corrected (and chance-floored) value for every possible count vector."""
    corr_vals = np.empty(len(outcomes))
    for m, c in enumerate(outcomes):
        n = c.sum()
        p_tilde = (c + epsilon) / (n + K * epsilon)
        corr_vals[m] = c.max() / n - (emax_multinom_exact(int(n), p_tilde) - p_tilde.max())
    return corr_vals, np.maximum(corr_vals, CHANCE)


def bootstrap_corrected_ceiling(counts, p_generator, epsilon, n_boot, rng):
    """Parametric bootstrap of the full corrected estimator.
    Bootstrap datasets are drawn from p_generator and each one is re-estimated
    with the same correction procedure."""
    n_vec = counts.sum(axis=1).astype(int)
    lookup = {}
    for n in np.unique(n_vec):
        outcomes = enumerate_counts(n)
        lookup[n] = (outcomes, *corrected_values_for_outcomes(outcomes, epsilon))

    boot = np.zeros(n_boot)
    boot_floor = np.zeros(n_boot)
    for t, n in enumerate(n_vec):
        outcomes, corr_vals, floor_vals = lookup[n]
        probs = multinomial_probs_for_outcomes(outcomes, p_generator[t])
        idx = rng.choice(len(outcomes), size=n_boot, p=probs / probs.sum())
        boot += corr_vals[idx]
        boot_floor += floor_vals[idx]
    return boot / len(n_vec), boot_floor / len(n_vec)


def cv_jackknife_ci(values, n_folds, n_repeats, alpha, rng):
    """Cross-validated CI for mean(values) via repeated K-fold delete-a-group
    jackknife. Because the corrected ceiling is a mean of per-triplet values
    (each triplet is corrected independently), leaving out a fold of triplets
    simply means averaging over the remaining triplets."""
    values = np.asarray(values)
    T = len(values)
    var_reps, loo_estimates = [], []
    for _ in range(n_repeats):
        folds = rng.permutation(T) % n_folds
        theta = np.array([values[folds != f].mean() for f in range(n_folds)])
        var_reps.append((n_folds - 1) / n_folds * np.sum((theta - theta.mean()) ** 2))
        loo_estimates.append(theta)
    se = np.sqrt(np.mean(var_reps))
    t_crit = stats.t.ppf(1 - alpha / 2, df=n_folds - 1)
    est = values.mean()
    return est, se, (est - t_crit * se, est + t_crit * se), np.concatenate(loo_estimates)


def get_percent_captured_var(rating_consistency, model_accuracy=MODEL_ACCURACY):
    """Model performance relative to the explainable variance, both
    corrected for the chance level of 1/3."""
    return (model_accuracy - CHANCE) / (rating_consistency - CHANCE)


# ----------------------------------------------------------------------------
# Load data & identify the odd-one-out word
# ----------------------------------------------------------------------------
print(f"Triplet type: {TRIPLET_TYPE} ({in_file})")

if TRIPLET_TYPE == "word_triplets":
    data = pd.read_csv(in_file)

    # choice is "link1"/"link2"/"link3" -> pick the corresponding word column
    words = data[["word1", "word2", "word3"]].to_numpy()
    choice_idx = data["choice"].str.replace("link", "").astype(int).to_numpy() - 1
    data["oddone"] = words[np.arange(len(data)), choice_idx]
    data["combination"] = [frozenset(w) for w in words]

    df = data[data.condition == 1].copy()  # noise-ceiling triplets
else:
    # Every trial is a noise-ceiling trial; map indices to concept names
    triplets = np.loadtxt(in_file, dtype=int)
    concept_names = pd.read_csv(labels_file).sort_values("integer")["word"].to_numpy()
    words = concept_names[triplets]
    df = pd.DataFrame({
        "oddone": words[:, 2],  # odd one out is always the last column
        "combination": [frozenset(w) for w in words],
    })

print(f"We have {len(df)} noise ceiling trials")

# ----------------------------------------------------------------------------
# Naive ceiling: how often was the "correct" (most common) odd-one-out chosen
# ----------------------------------------------------------------------------
results = []
single_occurrence_combinations = set()

for name, group in df.groupby("combination"):
    oddone_counts = Counter(group["oddone"])
    most_common_oddone, count = oddone_counts.most_common(1)[0]
    total_count = len(group)

    if total_count == 1:
        single_occurrence_combinations.add(name)

    triplet_words = sorted(name)
    results.append({
        "combination": name,
        "word_a": triplet_words[0],
        "word_b": triplet_words[1],
        "word_c": triplet_words[2],
        # full count vector (incl. zeros) needed for the bias correction
        "count_a": oddone_counts.get(triplet_words[0], 0),
        "count_b": oddone_counts.get(triplet_words[1], 0),
        "count_c": oddone_counts.get(triplet_words[2], 0),
        "most_common_oddone": most_common_oddone,
        "count_common": count,
        "count_total": total_count,
        "percent_correct": count / total_count,
    })

result_df = pd.DataFrame(results)
result_df = result_df[result_df.count_total > 1].reset_index(drop=True)

if TRIPLET_TYPE == "word_triplets":
    # NOTE: some triplets were accidentally labeled as nc triplets but only occur once.
    # Change their condition to 0
    data.loc[data["combination"].isin(single_occurrence_combinations)
             & (data["condition"] == 1), "condition"] = 0
    data.drop(columns="combination").to_csv(
        pjoin(outdir, "2_wordTriplets_main_clean_edit.csv"), index=False)

print(f"We have {len(result_df)} nc triplets "
      f"({len(single_occurrence_combinations)} single-occurrence triplets relabeled)")
print(f"Naive % correct choices across triplets: "
      f"M = {result_df.percent_correct.mean():.4f}, SD = {result_df.percent_correct.std():.4f}")

# ----------------------------------------------------------------------------
# Bias correction (exact multinomial enumeration)
# ----------------------------------------------------------------------------
counts = result_df[["count_a", "count_b", "count_c"]].to_numpy(dtype=float)
n_vec = counts.sum(axis=1)
nc = corrected_ceiling_from_counts(counts, EPSILON)

result_df["p_tilde_max"] = nc["tilde_trip"]
result_df["E_boot_max"] = nc["expected_boot_trip"]
result_df["bias"] = nc["bias_trip"]
result_df["corr"] = nc["corr_trip"]
result_df["corr_chancefloor"] = nc["corr_trip_chancefloor"]

# ----------------------------------------------------------------------------
# Uncertainty: (a) parametric bootstrap, (b) cross-validated jackknife CI
# ----------------------------------------------------------------------------
q = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
if N_BOOT > 0:
    boot, boot_floor = bootstrap_corrected_ceiling(counts, nc["p_tilde"], EPSILON, N_BOOT, rng)
    boot_se, boot_ci = boot.std(ddof=1), np.percentile(boot, q)
    boot_se_floor, boot_ci_floor = boot_floor.std(ddof=1), np.percentile(boot_floor, q)
else:
    boot_se = boot_se_floor = np.nan
    boot_ci = boot_ci_floor = (np.nan, np.nan)

_, cv_se, cv_ci, _ = cv_jackknife_ci(nc["corr_trip"], N_FOLDS, N_CV_REPEATS, ALPHA, rng)
_, cv_se_floor, cv_ci_floor, _ = cv_jackknife_ci(
    nc["corr_trip_chancefloor"], N_FOLDS, N_CV_REPEATS, ALPHA, rng)

ci_pct = int(100 * (1 - ALPHA))
print(f"Unique triplets:                        {len(counts)}")
print(f"Mean / median per-triplet N:            {n_vec.mean():.3f} / {np.median(n_vec):.3f}")
print(f"Epsilon smoothing:                      {EPSILON}")
print(f"Naive mean max(phat_raw):               {nc['S_obs']:.6f}")
print(f"Exact bias-corrected mean ceiling:      {nc['S_corr']:.6f}")
print(f"  Bootstrap SE / {ci_pct}% CI:               {boot_se:.6f}  [{boot_ci[0]:.6f}, {boot_ci[1]:.6f}]")
print(f"  {N_FOLDS}-fold CV jackknife SE / {ci_pct}% CI:   {cv_se:.6f}  [{cv_ci[0]:.6f}, {cv_ci[1]:.6f}]")
print(f"Chance-floored sensitivity estimate:    {nc['S_corr_chancefloor']:.6f}")
print(f"  Bootstrap SE / {ci_pct}% CI:               {boot_se_floor:.6f}  [{boot_ci_floor[0]:.6f}, {boot_ci_floor[1]:.6f}]")
print(f"  {N_FOLDS}-fold CV jackknife SE / {ci_pct}% CI:   {cv_se_floor:.6f}  [{cv_ci_floor[0]:.6f}, {cv_ci_floor[1]:.6f}]")

# Save per-triplet results
result_df.to_csv(pjoin(outdir, f"{out_prefix}_main_clean_noisCeiling.csv"), index=False)
pd.DataFrame([{
    "S_obs": nc["S_obs"], "S_corr": nc["S_corr"],
    "S_corr_chancefloor": nc["S_corr_chancefloor"],
    "boot_SE": boot_se, "boot_CI_low": boot_ci[0], "boot_CI_high": boot_ci[1],
    "cv_SE": cv_se, "cv_CI_low": cv_ci[0], "cv_CI_high": cv_ci[1],
    "epsilon": EPSILON, "n_boot": N_BOOT, "n_folds": N_FOLDS,
    "n_cv_repeats": N_CV_REPEATS, "alpha": ALPHA, "seed": SEED,
}]).to_csv(pjoin(outdir, f"{out_prefix}_noiseCeiling_summary.csv"), index=False)

# ----------------------------------------------------------------------------
# % of explainable variance captured by the model
# ----------------------------------------------------------------------------
# Usually we compute this as model-var / explainable-var, but we have to
# correct for the random choice probability of 1/3.
# Note: a higher ceiling -> a lower % captured, so the CI bounds swap.
print(f"Our model captured {get_percent_captured_var(nc['S_corr']):.4f} of explainable variance "
      f"(bias-corrected ceiling = {nc['S_corr']:.4f}, model accuracy = {MODEL_ACCURACY})")
print(f"  {ci_pct}% CI (CV jackknife): [{get_percent_captured_var(cv_ci[1]):.4f}, "
      f"{get_percent_captured_var(cv_ci[0]):.4f}]")
if N_BOOT > 0:
    print(f"  {ci_pct}% CI (bootstrap):    [{get_percent_captured_var(boot_ci[1]):.4f}, "
          f"{get_percent_captured_var(boot_ci[0]):.4f}]")
print(f"  (naive, uncorrected ceiling would give "
      f"{get_percent_captured_var(nc['S_obs']):.4f})")
