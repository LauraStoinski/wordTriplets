
"""Statistical contrasts for held-out ridge decoding of word/image dimensions.

No model fitting: reads ridge_predict_*_heldout_predictions.npz and label CSVs.

Input: repeated K-fold cross-validation (Fig5_dim_decoding.py, RUN_REPEATED_CV),
stored in <decode_dims_from_embedding>/repeated_cv/. Every object has one
out-of-fold prediction per repetition (y_pred_repeats). Per object and dimension
we use the squared error averaged across repetitions, so that
R2 = 1 - sum_objects(mean_rep squared error) / SST = mean over repetitions of the
pooled out-of-fold R2. (Averaging predictions first would act as an ensemble and
inflate R2.) Old single-split files (only y_pred) are still supported.

Analyses
--------
1. Within each target embedding and predictor, compare conceptual/visual/lexical
   dimension types (pairwise, where present).
2. Within each target embedding, compare all four predictors on mean R2 across
   *all* target dimensions.
3. For image-derived target dimensions, compare all four predictors separately
   within the conceptual and visual groups.
4. For image-derived targets, test model-by-dimension-type contrasts:
   (model A - model B)_visual - (model A - model B)_conceptual.
5. Optional pooled, planned hypothesis: mean(caption, DINOv2) -
   mean(word-derived, DeConf), for image conceptual/visual and their difference.

Inference unit: held-out objects, resampled with replacement (paired object
bootstrap), jointly for all models and dimensions. In every draw, R2 is
recomputed from the resampled SSE *and* the resampled test-set variance (SST),
so R2 is treated as a ratio estimator. Both the percentile 95% CI and the
two-sided p-value are taken from this same bootstrap distribution of the
contrast, so they are consistent by construction: p < .05 if and only if the
95% CI excludes zero (up to the +1 Monte Carlo correction).

Why not a sign-flip test: an earlier version used an object-level sign-flip
test on SSE/SST with SST held fixed. That ignores the strong covariance of SSE
and SST across objects for sparse dimensions, and for contrasts between
*different* dimension groups (analysis 1), where SST does not cancel, it gave
p-values that contradicted the bootstrap CIs.

The bootstrap p-value is approximate: with few dimensions in a group (e.g.
only 4 visual w21 dims) and heavy-tailed loadings, the bootstrap distribution
can be skewed; interpret such contrasts cautiously. Inference is conditional
on the fitting pipeline (ridge with nested alpha selection), the target
dimensions and the fold assignments; out-of-fold predictions come from slightly
different fold models, which the object bootstrap treats as fixed. Group R2
differences can reflect target reliability/sparsity.

Sparseness-adjusted variant: all analyses are repeated on R2 scores that are
linearly adjusted, per predictor, to the mean loading sum of the target
dimensions (as in Fig5_dim_decoding.py). Loading sums and slopes are
re-estimated in every bootstrap draw. Output: <outdir>_sparseness_adjusted.
Contrasts over 'All dimensions' are unaffected by the adjustment (it leaves
the mean across all dimensions unchanged).

P-value families: separate Holm corrections for analysis 1 within each target,
analysis 2 within each target, analysis 3 combined conceptual+visual, analysis
4 (interactions), and analysis 5 (pooled). The analyses were motivated by the
observed data; distinguish exploratory from pre-registered confirmatory claims.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
from itertools import combinations
from os.path import join as pjoin

import numpy as np
import pandas as pd

# ------------------------- USER SETTINGS -------------------------
rootdir = str(ROOT)
datadir = pjoin(rootdir, "results/decode_dims_from_embedding/repeated_cv")  # repeated K-fold CV outputs
outdir = pjoin(datadir, "dimension_type_statistics_hypotheses")

n_bootstrap = 20000  # used for both CIs and p-values; p resolution is ~1/n_bootstrap
random_seed = 0
alpha = 0.05

# IMPORTANT: Verify against the 'type' column in each dimension-label CSV.
type_groups = {
    "Conceptual": (0, 1),
    "Visual": (2,),
    "Lexical form": (3,),
}

label_paths = {
    "w21": pjoin(rootdir, "data/results/dim_labels_hannes_gpt.007_model21_edit.csv"),
    "i46": pjoin(rootdir, "data/results/dim_labels_hannes_gpt.006_model46_edit.csv"),
}

model_sources = {
    "w21": {
        "Image-derived": "i46",
        "DeConf": "Deconf",
        "Caption embedding": "openai-captions",
        "DINOv2": "dino",
    },
    "i46": {
        "Word-derived": "w21",
        "DeConf": "Deconf",
        "Caption embedding": "openai-captions",
        "DINOv2": "dino",
    },
}
# ---------------------------------------------------------------


def holm_correct(p_values):
    """Holm family-wise error correction, including tied values."""
    p_values = np.asarray(p_values, dtype=float)
    if len(p_values) == 0:
        return p_values.copy()
    if not np.isfinite(p_values).all():
        raise ValueError("Nonfinite p-values cannot be corrected.")
    order = np.argsort(p_values)
    adjusted_sorted = np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * p_values[order])
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1.0, adjusted_sorted)
    return adjusted


def load_dimset(dimset):
    """Load all models with validation of identical targets and test objects."""
    info = pd.read_csv(label_paths[dimset])
    if "type" not in info or "dim_label" not in info:
        raise ValueError(f"Missing 'type'/'dim_label' columns in label CSV for {dimset}.")
    info["type"] = pd.to_numeric(info["type"], errors="raise")
    if info["type"].isna().any():
        raise ValueError(f"Missing dimension types in {dimset}.")
    recognized = {code for codes in type_groups.values() for code in codes}
    unknown = set(info["type"].unique()) - recognized
    if unknown:
        raise ValueError(f"Unknown type codes for {dimset}: {unknown}. Check type_groups.")

    y = None
    losses = {}  # per object x dimension squared error (mean across CV repetitions)
    test_idx = None
    object_words = None
    expected_labels = info["dim_label"].astype(str).to_numpy()

    for model, source in model_sources[dimset].items():
        path = pjoin(datadir, f"ridge_predict_{dimset}_from_{source}_heldout_predictions.npz")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {path}. The existing saved predictions are required; this script does not refit.")
        with np.load(path, allow_pickle=False) as data:
            required = ("y_true", "y_pred", "test_idx", "dim_labels", "test_r2")
            missing = [key for key in required if key not in data]
            if missing:
                raise ValueError(f"{path}: missing keys {missing}.")
            target = np.asarray(data["y_true"], dtype=float)
            if "y_pred_repeats" in data:   # repeated K-fold CV: (n_repeats, n_objects, n_dims)
                pred = np.asarray(data["y_pred_repeats"], dtype=float)
            else:                          # old single split: (n_objects, n_dims)
                pred = np.asarray(data["y_pred"], dtype=float)[None]
            idx = data["test_idx"].copy()
            labels = data["dim_labels"].astype(str)
            test_r2 = np.asarray(data["test_r2"], dtype=float)
            words = data["object_words"].copy() if "object_words" in data else None

        if target.ndim != 2 or pred.shape[1:] != target.shape or not np.isfinite(target).all() or not np.isfinite(pred).all():
            raise ValueError(f"Invalid target/predictions for {dimset} / {model}.")
        if not np.array_equal(labels, expected_labels):
            raise ValueError(f"Dimension label order mismatch for {dimset} / {model}.")
        if len(idx) != len(target) or len(info) != target.shape[1]:
            raise ValueError(f"Shape/order mismatch for {dimset} / {model}.")
        sst = ((target - target.mean(axis=0)) ** 2).sum(axis=0)
        if np.any(sst <= 1e-12):
            raise ValueError(f"Some held-out target dimensions are constant for {dimset} / {model}.")
        loss = ((pred - target) ** 2).mean(axis=0)   # mean over repetitions
        observed_r2 = 1 - loss.sum(axis=0) / sst
        if not np.allclose(observed_r2, test_r2, rtol=1e-8, atol=1e-8):
            raise ValueError(f"Saved test_r2 does not match predictions for {dimset} / {model}.")

        if y is None:
            y = target
            test_idx = idx
            object_words = words
        else:
            if not np.array_equal(test_idx, idx) or not np.allclose(y, target, atol=1e-10, rtol=0):
                raise ValueError(f"Models predict different target objects/loadings for {dimset} / {model}.")
            if object_words is not None and words is not None and not np.array_equal(object_words, words):
                raise ValueError(f"Held-out object names differ for {dimset} / {model}.")
        losses[model] = loss

    groups = {"All dimensions": np.arange(y.shape[1])}
    for name, codes in type_groups.items():
        idx = np.flatnonzero(info["type"].isin(codes).to_numpy())
        if len(idx):
            groups[name] = idx

    print(f"\n{dimset}: {len(y)} held-out objects, {y.shape[1]} dimensions, "
          f"{pred.shape[0]} CV repetition(s)")
    for name, idx in groups.items():
        if name != "All dimensions":
            preview = ", ".join(info.iloc[idx]["dim_label"].astype(str).tolist()[:5])
            print(f"  {name}: {len(idx)} dims; examples: {preview}")

    return info, y, losses, groups


def sparseness_adjust(sparseness, r2):
    """Linear sparseness adjustment along the last axis (dimensions).

    Per predictor, R2 is regressed on sparseness (loading sum) across target
    dimensions and adjusted to the mean sparseness:
    r2_adj = r2 - slope * (s - mean(s)). Same as Fig5_dim_decoding.sparseness_adjust.
    sparseness: (..., n_dims), broadcastable against r2: (..., n_dims).
    """
    s_c = sparseness - sparseness.mean(axis=-1, keepdims=True)
    r2_c = r2 - r2.mean(axis=-1, keepdims=True)
    slope = (s_c * r2_c).sum(axis=-1, keepdims=True) / (s_c ** 2).sum(axis=-1, keepdims=True)
    return r2 - slope * s_c


def point_scores(y, losses, groups, adjust=False):
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    r2_dims = {model: 1 - loss.sum(axis=0) / sst for model, loss in losses.items()}
    if adjust:
        sparseness = y.sum(axis=0)  # loading sum per target dimension
        r2_dims = {model: sparseness_adjust(sparseness, r2) for model, r2 in r2_dims.items()}
    means = {(model, group): float(r2_dims[model][idx].mean()) for model in losses for group, idx in groups.items()}
    return r2_dims, means


def bootstrap_scores(y, losses, groups, n_boot, seed, adjust=False):
    """One paired object bootstrap for all groups/models; recompute SST each draw.

    adjust=True: in every draw, the loading sums and the per-predictor
    sparseness slope are re-estimated from the resampled objects, so the CI
    includes the uncertainty of the adjustment itself.
    """
    n_objects, n_dims = y.shape
    model_names = list(losses)
    rng = np.random.default_rng(seed)
    loss_matrix = np.concatenate([losses[model] for model in model_names], axis=1)
    result = {(model, group): np.empty(n_boot, dtype=float) for model in model_names for group in groups}

    batch_size = 150
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        counts = rng.multinomial(n_objects, np.full(n_objects, 1 / n_objects), size=size)
        sums = counts @ y
        sst = counts @ (y ** 2) - sums ** 2 / n_objects
        sse = (counts @ loss_matrix).reshape(size, len(model_names), n_dims)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2 = 1 - sse / sst[:, None, :]
        r2 = np.where(sst[:, None, :] > 1e-12, r2, np.nan)
        if adjust:
            r2 = sparseness_adjust(sums[:, None, :], r2)  # sums = resampled loading sums
        for model_index, model in enumerate(model_names):
            for group, dim_idx in groups.items():
                result[(model, group)][start:start + size] = r2[:, model_index, dim_idx].mean(axis=1)
    return result


def bootstrap_p_value(boot_differences):
    """Two-sided bootstrap p-value for H0: contrast = 0 (percentile-interval inversion).

    p = 2 * min(P*(diff <= 0), P*(diff >= 0)), with a +1 correction so p > 0.
    p < alpha corresponds to zero lying outside the (1 - alpha) percentile CI
    computed from the same draws.
    """
    n_boot = len(boot_differences)
    n_le = np.count_nonzero(boot_differences <= 0)
    n_ge = np.count_nonzero(boot_differences >= 0)
    return min(1.0, 2 * (min(n_le, n_ge) + 1) / (n_boot + 1))


def compare(analysis, family, dimset, label, terms, means, boot_scores, metadata=None):
    """Test a linear contrast of group-mean R2 values.

    terms = [(coefficient, model, group), ...], with coefficients summing to zero.
    E.g., conceptual - visual within a model: [(1,m,'Conceptual'),(-1,m,'Visual')].
    CI and p-value both come from the same paired object bootstrap.
    """
    total_weight = sum(coef for coef, _, _ in terms)
    if not np.isclose(total_weight, 0, atol=1e-12):
        raise ValueError(f"Contrast coefficients do not sum to zero: {label}.")
    observed = sum(coef * means[(model, group)] for coef, model, group in terms)

    differences = sum(coef * boot_scores[(model, group)] for coef, model, group in terms)
    valid = differences[np.isfinite(differences)]
    if len(valid) < 0.95 * len(differences):
        raise ValueError(f"Too many invalid bootstrap draws ({len(valid)}/{len(differences)}) for {label}.")
    ci_low, ci_high = np.quantile(valid, [0.025, 0.975])
    p_value = bootstrap_p_value(valid)

    row = {
        "analysis": analysis,
        "family": family,
        "dimset": dimset,
        "contrast": label,
        "delta_mean_r2": observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_bootstrap_two_sided": p_value,
        "n_bootstrap_valid": len(valid),
        "terms": " + ".join(f"{coef:+g}*{model}[{group}]" for coef, model, group in terms),
    }
    if metadata:
        row.update(metadata)
    return row


def analyze_dimset(dimset, seed, adjust=False):
    info, y, losses, groups = load_dimset(dimset)
    r2_dims, means = point_scores(y, losses, groups, adjust=adjust)
    boot_scores = bootstrap_scores(y, losses, groups, n_bootstrap, seed + 17, adjust=adjust)
    models = list(losses)
    rows = []
    mean_rows = []
    dim_rows = []

    for model in models:
        for group, idx in groups.items():
            mean_rows.append({"dimset": dimset, "predictor": model, "dimension_type": group,
                              "n_dimensions": len(idx), "n_test_objects": len(y),
                              "mean_test_r2": means[(model, group)],
                              "median_test_r2": float(np.median(r2_dims[model][idx]))})
        for dim_index, score in enumerate(r2_dims[model]):
            group = next((name for name, idx in groups.items() if name != "All dimensions" and dim_index in idx), "Unknown")
            dim_rows.append({"dimset": dimset, "predictor": model, "dimension": dim_index + 1,
                             "dimension_label": str(info.iloc[dim_index]["dim_label"]),
                             "dimension_type": group, "test_r2": float(score)})

    def add(analysis, family, label, terms, metadata=None):
        rows.append(compare(analysis, family, dimset, label, terms, means, boot_scores, metadata))

    # 1: Which dimension types are more predictable WITHIN each predictor?
    dim_groups = [name for name in type_groups if name in groups]
    for model in models:
        for group_a, group_b in combinations(dim_groups, 2):
            terms = [(1.0, model, group_a), (-1.0, model, group_b)]
            add("1_within_predictor_dimension_types", f"1_{dimset}_types_within_predictors",
                f"{model}: {group_a} - {group_b}", terms,
                {"predictor_a": model, "type_a": group_a, "type_b": group_b,
                 "mean_r2_a": means[(model, group_a)], "mean_r2_b": means[(model, group_b)]})

    # 2: Which models predict all dimensions of the target representation best?
    for model_a, model_b in combinations(models, 2):
        terms = [(1.0, model_a, "All dimensions"), (-1.0, model_b, "All dimensions")]
        add("2_overall_predictor_comparisons", f"2_{dimset}_overall_models",
            f"{model_a} - {model_b}, all dimensions", terms,
            {"predictor_a": model_a, "predictor_b": model_b, "dimension_type": "All dimensions",
             "mean_r2_a": means[(model_a, "All dimensions")],
             "mean_r2_b": means[(model_b, "All dimensions")]})

    if dimset == "i46":
        if not all(name in groups for name in ("Conceptual", "Visual")):
            raise ValueError("Image-derived labels need both Conceptual and Visual for analyses 3-5.")

        # 3: Predictor comparisons WITHIN image-derived conceptual/visual dims.
        for group in ("Conceptual", "Visual"):
            for model_a, model_b in combinations(models, 2):
                terms = [(1.0, model_a, group), (-1.0, model_b, group)]
                add("3_image_model_comparisons_by_type", "3_i46_conceptual_and_visual_models",
                    f"{group}: {model_a} - {model_b}", terms,
                    {"predictor_a": model_a, "predictor_b": model_b,
                     "dimension_type": group, "mean_r2_a": means[(model_a, group)],
                     "mean_r2_b": means[(model_b, group)]})

        # 4: Is a particular model advantage LARGER for visual than conceptual?
        # This is the interaction that the statement 'particularly pronounced for
        # visual characteristics' requires, beyond within-type significance.
        for model_a, model_b in combinations(models, 2):
            terms = [(1.0, model_a, "Visual"), (-1.0, model_b, "Visual"),
                     (-1.0, model_a, "Conceptual"), (1.0, model_b, "Conceptual")]
            add("4_image_model_by_type_interactions", "4_i46_model_by_type_interactions",
                f"({model_a} - {model_b}) Visual - Conceptual", terms,
                {"predictor_a": model_a, "predictor_b": model_b, "type_a": "Visual",
                 "type_b": "Conceptual", "visual_model_gap": means[(model_a, "Visual")] - means[(model_b, "Visual")],
                 "conceptual_model_gap": means[(model_a, "Conceptual")] - means[(model_b, "Conceptual")]})

        # 5: One pre-defined composite hypothesis about exemplar specificity.
        # Pooled contrast is the *average* across two heterogeneous models per
        # class; retain individual model comparisons above for interpretation.
        exemplar = ("Caption embedding", "DINOv2")
        concept_level = ("Word-derived", "DeConf")
        pooled_terms = {}
        for group in ("All dimensions", "Conceptual", "Visual"):
            terms = [(0.5, model, group) for model in exemplar]
            terms += [(-0.5, model, group) for model in concept_level]
            pooled_terms[group] = terms
            add("5_image_pooled_exemplar_contrast", "5_i46_pooled_exemplar_vs_concept",
                f"Mean(Caption,DINO) - Mean(Word,DeConf), {group}", terms,
                {"dimension_type": group})
        terms = pooled_terms["Visual"] + [(-coef, model, group) for coef, model, group in pooled_terms["Conceptual"]]
        add("5_image_pooled_exemplar_contrast", "5_i46_pooled_exemplar_vs_concept",
            "Pooled exemplar advantage: Visual - Conceptual", terms,
            {"type_a": "Visual", "type_b": "Conceptual"})

    return rows, mean_rows, dim_rows


def main():
    if n_bootstrap < 1000:
        raise ValueError("Use at least 1000 bootstrap replicates (CIs and p-values both depend on them).")
    # Raw R2 (primary) and linearly sparseness-adjusted R2 (loading sum), same bootstrap draws.
    for adjust, variant_outdir in ((False, outdir), (True, outdir + "_sparseness_adjusted")):
        print(f"\n==================== {'SPARSENESS-ADJUSTED' if adjust else 'RAW'} R2 ====================")
        run_variant(adjust, variant_outdir)


def run_variant(adjust, outdir):
    os.makedirs(outdir, exist_ok=True)
    comparisons = []
    means = []
    dimensions = []
    for dimset_index, dimset in enumerate(("w21", "i46")):
        rows, mean_rows, dim_rows = analyze_dimset(dimset, random_seed + 100000 * dimset_index, adjust=adjust)
        comparisons.extend(rows)
        means.extend(mean_rows)
        dimensions.extend(dim_rows)

    comparison_df = pd.DataFrame(comparisons)
    comparison_df["p_holm_within_family"] = np.nan
    comparison_df["n_family_tests"] = 0
    for family, idx in comparison_df.groupby("family", sort=False).groups.items():
        pvals = comparison_df.loc[idx, "p_bootstrap_two_sided"].to_numpy()
        comparison_df.loc[idx, "p_holm_within_family"] = holm_correct(pvals)
        comparison_df.loc[idx, "n_family_tests"] = len(pvals)
        print(f"Correction family {family}: {len(pvals)} tests")
    comparison_df["significant_holm"] = comparison_df["p_holm_within_family"] < alpha

    # Sanity check: unadjusted p and the 95% CI come from the same bootstrap,
    # so "p < .05" and "CI excludes 0" must agree (barring exact ties at the border).
    ci_excludes_zero = (comparison_df["ci95_low"] > 0) | (comparison_df["ci95_high"] < 0)
    mismatch = comparison_df[ci_excludes_zero != (comparison_df["p_bootstrap_two_sided"] < 0.05)]
    if len(mismatch):
        print("[WARN] CI/p disagreement (borderline Monte Carlo cases):")
        print(mismatch[["dimset", "contrast", "ci95_low", "ci95_high", "p_bootstrap_two_sided"]].to_string(index=False))

    pd.DataFrame(means).to_csv(pjoin(outdir, "00_group_mean_test_r2.csv"), index=False)
    pd.DataFrame(dimensions).to_csv(pjoin(outdir, "00_dimension_level_test_r2.csv"), index=False)
    comparison_df.to_csv(pjoin(outdir, "all_statistical_contrasts.csv"), index=False, float_format="%.12g")
    output_names = {
        "1_within_predictor_dimension_types": "01_within_predictor_compare_dimension_types.csv",
        "2_overall_predictor_comparisons": "02_overall_compare_predictor_models.csv",
        "3_image_model_comparisons_by_type": "03_image_compare_models_conceptual_visual.csv",
        "4_image_model_by_type_interactions": "04_image_model_by_type_interactions.csv",
        "5_image_pooled_exemplar_contrast": "05_image_pooled_exemplar_specific_advantage.csv",
    }
    for analysis, filename in output_names.items():
        sub = comparison_df[comparison_df["analysis"] == analysis].copy()
        sub.to_csv(pjoin(outdir, filename), index=False, float_format="%.12g")
        print(f"\n{analysis}")
        columns = ["dimset", "contrast", "delta_mean_r2", "ci95_low", "ci95_high", "p_bootstrap_two_sided", "p_holm_within_family"]
        print(sub[columns].to_string(index=False, float_format=lambda val: f"{val:.5f}"))

    print(f"\nSaved all results to {outdir}")
    print("Primary p-values for reporting: p_holm_within_family (not the unadjusted p-values).")


if __name__ == "__main__":
    main()
    