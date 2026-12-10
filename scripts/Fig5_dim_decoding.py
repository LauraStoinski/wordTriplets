"""

Which dimensions are shared or unique between iamge vs. word representations? 
Or between images, words and the other norms we have?

I tried two versions: 
    1. Quantify the level uniqueness/sharedness on terms of max correlation of a given word-dim
    with ANY dimensions of the other object embedding norm
    Note: this only makes sense when comparing the behavioral embeddings as t
    compuational model featues may not be interpreable on their own. So I do not report this analysis in the paper.
    But they are very similar for the behavioral model (i.e. strong match for conceptual, weaker match for lexical-word- and visual-iamge dimensions)
    
    2. ridge-based approach: predict a given word-dim from all image-dims (and the other way around).

Ridge evaluation (RUN_REPEATED_CV, default): repeated K-fold cross-validation over
ALL objects (N_REPEATS x N_SPLITS, identical fold assignments for every predictor).
Within each outer training fold, predictors are z-scored and the ridge penalty is
selected per target dimension by an inner INNER_SPLITS-fold CV over ALPHAS. Every
object thus receives one out-of-fold prediction per repetition. R2 per dimension
is computed from the pooled out-of-fold predictions of each repetition and averaged
across repetitions (= 1 - mean_rep(SSE) / SST). Results go to <resdir>/repeated_cv/
with the same file names/columns as the single-split version.

The old single 80/20 split (RUN_SINGLE_SPLIT) is kept for reference.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import joblib
import os
from os.path import join as pjoin
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from utils import ridge_regression_matrix_cv # linear_regression_matrix,
import pandas as pd
from utils import get_dnn_1388, make_train_test_split
import numpy as np
 
rootdir = str(ROOT)
resdir = pjoin(rootdir,  "results/decode_dims_from_embedding")
os.makedirs(resdir, exist_ok=True)


# LOAD EMBEDDINGS ----------------------------------------------
labels = pd.read_csv(pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv"))
words = labels['word'].tolist()

# # word-derived  
labs_w21 = pd.read_csv(pjoin(rootdir, "data/results/dim_labels_hannes_gpt.007_model21_edit.csv"))
w21 =  np.load(pjoin(rootdir, "data/results/model_0.007/21/weights_sorted.npy")) 

# image-derived  
labs_i46 = pd.read_csv(pjoin(rootdir, "data/results/dim_labels_hannes_gpt.006_model46_edit.csv"))
i46 =  np.load(pjoin(rootdir, "data/results/model_0.006_img/46/weights_sorted.npy")) 
    
    # DeConf
sense_dict = joblib.load(pjoin(rootdir, "data/senseVec/semantic-embedding_sensevec-augmented-with-wordvec_things_subset1388.pkl"))
key_list = list(sense_dict)  # preserves insertion order
sense = np.stack([sense_dict[k] for k in key_list], axis=0)

    #  DINOv2
dino =  joblib.load(open(pjoin(rootdir, "data/cls_last_dinov2_small_things27961.pkl"), "rb"))
words_dino = [word[:-4] for word in dino.keys()]
i_dino =  [i for i, w in enumerate(words_dino) if w in words]
dino = get_dnn_1388(dino, i_dino)


    # OPenAI text embedding
text = joblib.load(open(pjoin(rootdir,"data/image_description_1854_thing_openAI_embedding.pkl"), "rb"))
words_text = text.keys()
text= np.stack(
    [text[uid]["embedding"] for uid in words],
    axis=0
)



# SPARSITY CONTROL --------------------------------------------
def gini_sparsity(y):
    """Gini coefficient per target dimension (columns); 0 = even, 1 = sparse."""
    values = np.abs(np.asarray(y, dtype=float))
    sorted_values = np.sort(values, axis=0)
    n_objects = sorted_values.shape[0]
    totals = sorted_values.sum(axis=0)
    ranks = np.arange(1, n_objects + 1, dtype=float)[:, None]
    weighted_sum = (ranks * sorted_values).sum(axis=0)
    gini = np.full(totals.shape, np.nan, dtype=float)
    np.divide(2 * weighted_sum, n_objects * totals, out=gini, where=totals > 0)
    gini[totals > 0] -= (n_objects + 1) / n_objects
    return gini


def loading_sum(y):
    """Sparseness per target dimension: sum of object loadings (low = sparse / less important)."""
    return np.asarray(y, dtype=float).sum(axis=0)


def sparseness_adjust(sparseness, r2):
    """Linear adjustment of R2 to the mean sparseness across dimensions.

    Fits R2 ~ sparseness across target dimensions and removes the predicted
    deviation: r2_adj = r2 - slope * (sparseness - mean(sparseness)).
    Returns (r2_adjusted, slope).
    """
    sparseness = np.asarray(sparseness, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    valid = np.isfinite(sparseness) & np.isfinite(r2)
    if valid.sum() < 3 or np.std(sparseness[valid]) < 1e-12:
        raise ValueError("Cannot estimate sparseness adjustment: too few varying valid dimensions.")
    slope = np.polyfit(sparseness[valid], r2[valid], deg=1)[0]
    return r2 - slope * (sparseness - np.mean(sparseness[valid])), slope


def adjust_decoding_for_sparsity(sparsity, cv_r2, train_r2, test_r2):
    """Adjust scores to the mean sparsity, using the CV-score slope only."""
    sparsity = np.asarray(sparsity, dtype=float)
    cv_r2 = np.asarray(cv_r2, dtype=float)
    valid = np.isfinite(sparsity) & np.isfinite(cv_r2)
    if valid.sum() < 3 or np.std(sparsity[valid]) < 1e-12:
        raise ValueError("Cannot estimate sparsity adjustment: too few varying valid dimensions.")

    # Estimate the association without using the held-out test scores.
    slope = np.polyfit(sparsity[valid], cv_r2[valid], deg=1)[0]
    mean_sparsity = np.mean(sparsity[valid])
    correction = slope * (sparsity - mean_sparsity)
    return train_r2 - correction, cv_r2 - correction, test_r2 - correction, slope
#  ----------------------------------------------------------


# Save object-level held-out predictions for later paired model comparisons.
def save_heldout_ridge_predictions(y_test, y_pred, test_r2, train_idx, test_idx, labels, outname):
    """Save targets and predictions from the exact fitted final ridge models."""
    
    y_true = np.asarray(y_test, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    reconstructed_r2 = r2_score(y_true, y_pred, multioutput="raw_values")
    if not np.allclose(reconstructed_r2, test_r2, rtol=1e-10, atol=1e-10, equal_nan=True):
        raise ValueError(f"Saved predictions do not reproduce test_r2 for {outname}.")

    prediction_path = os.path.splitext(outname)[0] + "_heldout_predictions.npz"
    np.savez_compressed(
        prediction_path,
        y_true=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        train_idx=np.asarray(train_idx),
        test_idx=np.asarray(test_idx),
        object_words=np.asarray(words)[test_idx],
        dim_indices=np.arange(y_test.shape[1]),
        dim_labels=labels["dim_label"].to_numpy(dtype=str),
        dim_labels_short=labels["dim_label_short"].to_numpy(dtype=str),
        test_r2=np.asarray(test_r2),
    )



def predict_y_from_X(y, X, labels, outname):
    
    # make test and train
    x_train, y_train, x_test, y_test, train_idx, test_idx = make_train_test_split(
        x_matrix=X,
        y_matrix=y,
        test_size=0.2,
        random_state=0,
    )

    alphas = np.logspace(-4, 6, 31)
    
    # Exact predictions.
    coefs, best_lambdas, train_r2, cv_r2, test_r2, test_predictions = ridge_regression_matrix_cv(
        y_matrix=y_train,
        x_matrix=x_train,
        alphas=alphas,
        cv=5,
        x_test=x_test,
        y_test=y_test,
        return_test_predictions=True,  # >>> ADDED
    )
 
    
    # Sparseness (loading sum) from training targets only; adjust using CV association.
    sparsity = loading_sum(y_train)
    train_r2_adjusted, cv_r2_adjusted, test_r2_adjusted, sparsity_slope = adjust_decoding_for_sparsity(
        sparsity, cv_r2, train_r2, test_r2)
    # 
    
    labs = labels["dim_label"]
    labs_short = labels["dim_label_short"]
    color = labels["col_d66"]
    df = pd.DataFrame({
        "dim_label": labs,
        "dim_label_short": labs_short,
        "dim_color": color,
        "coefs": list(coefs.T),
        "train_r2": train_r2,
        "cv_r2": cv_r2,
        "test_r2": test_r2,
        "best_lamdas": best_lambdas,

        "loading_sum": sparsity,
        "train_r2_sparsity_adjusted": train_r2_adjusted,
        "cv_r2_sparsity_adjusted": cv_r2_adjusted,
        "test_r2_sparsity_adjusted": test_r2_adjusted,
        "sparsity_adjustment_slope": sparsity_slope,

    })
    df.to_csv(outname, index=False)

    # Store paired-test inputs without performing statistical tests.
    save_heldout_ridge_predictions(y_test, test_predictions, test_r2, train_idx, test_idx, labels, outname)


# REPEATED K-FOLD CROSS-VALIDATION ---------------------------------------------
RUN_CORRELATION = True    # max-correlation analysis (single train/test split, unchanged)
RUN_SINGLE_SPLIT = False  # old ridge: one 80/20 split -> <resdir>/ridge_predict_*.csv
RUN_REPEATED_CV = True    # new ridge: repeated K-fold CV -> <resdir>/repeated_cv/ridge_predict_*.csv

N_SPLITS = 5              # outer folds (each object is held out once per repetition)
N_REPEATS = 10            # repetitions with different fold assignments (seeds 0..N_REPEATS-1)
INNER_SPLITS = 5          # inner folds for selecting the ridge penalty
INNER_SEED = 0
ALPHAS = np.logspace(-4, 6, 31)
cvdir = pjoin(resdir, "repeated_cv")


def _r2_columns(y_true, y_pred):
    """Per-column R2 like sklearn.r2_score (constant target: 1 if perfect else 0).

    y_true: (n, d); y_pred: (..., n, d) -> (..., d)
    """
    sse = ((y_true - y_pred) ** 2).sum(axis=-2)
    sst = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1 - sse / sst
    return np.where(sst > 0, r2, np.where(sse == 0, 1.0, 0.0))


class _SVDRidge:
    """Ridge with intercept for many alphas/targets at once, from one SVD.

    Identical to sklearn Ridge(alpha, fit_intercept=True) on the same (already
    scaled) X: coef = V diag(s / (s^2 + alpha)) U^T (y - mean(y)).
    """

    def __init__(self, x, y):
        self.x_mean = x.mean(axis=0)
        self.y_mean = y.mean(axis=0)
        u, self.s, self.vt = np.linalg.svd(x - self.x_mean, full_matrices=False)
        self.uty = u.T @ (y - self.y_mean)                      # (k, d)

    def _shrink(self, alphas):
        return self.s[None, :] / (self.s[None, :] ** 2 + np.asarray(alphas)[:, None])  # (a, k)

    def predict_all_alphas(self, x_eval, alphas):
        """Predictions for every alpha: (n_alphas, n_eval, n_targets)."""
        xv = (x_eval - self.x_mean) @ self.vt.T                 # (n_eval, k)
        return np.stack([xv @ (f[:, None] * self.uty) for f in self._shrink(alphas)]) + self.y_mean

    def coefs(self, alpha_per_target):
        """Coefficients (n_features, n_targets) with one alpha per target."""
        return self.vt.T @ (self._shrink(alpha_per_target).T * self.uty)


def _select_alpha_inner_cv(xs, y, alphas, inner_splits=INNER_SPLITS, inner_seed=INNER_SEED):
    """Per-target alpha maximising mean inner-fold R2 (first maximum, as RidgeCV/GridSearchCV)."""
    inner = KFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)
    inner_r2 = np.zeros((len(alphas), y.shape[1]))
    for itr, ival in inner.split(xs):
        pred = _SVDRidge(xs[itr], y[itr]).predict_all_alphas(xs[ival], alphas)
        inner_r2 += _r2_columns(y[ival], pred)
    return np.argmax(inner_r2 / inner_splits, axis=0)


def fit_predict_nested_ridge(x_train, y_train, x_test, alphas=ALPHAS):
    """Scale on train, choose alpha per target by inner CV, refit on train, predict test.

    Same pipeline as utils.ridge_regression_matrix_cv (StandardScaler -> RidgeCV
    with inner KFold(INNER_SPLITS, shuffle, INNER_SEED) -> Ridge refit).
    Returns predictions (n_test, n_targets) and chosen alphas (n_targets,).
    """
    scaler = StandardScaler().fit(x_train)
    xs_train, xs_test = scaler.transform(x_train), scaler.transform(x_test)
    best = _select_alpha_inner_cv(xs_train, y_train, alphas)
    pred = _SVDRidge(xs_train, y_train).predict_all_alphas(xs_test, alphas)
    return pred[best, :, np.arange(y_train.shape[1])].T, alphas[best]


def fit_full_data_coefs(X, y, alphas=ALPHAS):
    """Descriptive coefficients (original feature units) from a fit on all objects."""
    scaler = StandardScaler().fit(X)
    xs = scaler.transform(X)
    best = _select_alpha_inner_cv(xs, y, alphas)
    coefs = _SVDRidge(xs, y).coefs(alphas[best]) / scaler.scale_[:, None]
    return coefs, alphas[best]


def predict_y_from_X_repeated_cv(y, X, labels, outname,
                                 n_splits=N_SPLITS, n_repeats=N_REPEATS, alphas=ALPHAS):
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n_objects, n_dims = y.shape
    if X.shape[0] != n_objects:
        raise ValueError("X and y must have the same number of objects.")

    preds = np.full((n_repeats, n_objects, n_dims), np.nan)
    fold_ids = np.full((n_repeats, n_objects), -1, dtype=int)
    chosen_alphas = np.full((n_repeats, n_splits, n_dims), np.nan)

    for rep in range(n_repeats):
        # fold assignment depends only on n_objects and rep -> identical for all predictors
        outer = KFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for k, (tr, te) in enumerate(outer.split(X)):
            preds[rep][te], chosen_alphas[rep, k] = fit_predict_nested_ridge(X[tr], y[tr], X[te], alphas)
            fold_ids[rep, te] = k
    if not np.isfinite(preds).all() or (fold_ids < 0).any():
        raise RuntimeError(f"Missing out-of-fold predictions for {outname}.")

    # R2 per dimension from pooled out-of-fold predictions, averaged across repetitions
    r2_per_repeat = _r2_columns(y, preds)                      # (n_repeats, n_dims)
    test_r2 = r2_per_repeat.mean(axis=0)                       # == 1 - mean_rep(SSE) / SST

    # Sparseness = loading sum per dimension; adjust R2 to the mean loading sum
    sparseness = loading_sum(y)
    test_r2_adjusted, slope = sparseness_adjust(sparseness, test_r2)

    coefs, alpha_full = fit_full_data_coefs(X, y, alphas)
    alpha_flat = chosen_alphas.reshape(-1, n_dims)

    df = pd.DataFrame({
        "dim_label": labels["dim_label"],
        "dim_label_short": labels["dim_label_short"],
        "dim_color": labels["col_d66"],
        "coefs": list(coefs.T),                                # full-data fit, descriptive only
        "test_r2": test_r2,                                    # out-of-fold R2, mean over repeats
        "test_r2_sd_across_repeats": r2_per_repeat.std(axis=0, ddof=1) if n_repeats > 1 else np.nan,
        "test_r2_min_across_repeats": r2_per_repeat.min(axis=0),
        "test_r2_max_across_repeats": r2_per_repeat.max(axis=0),
        "loading_sum": sparseness,                             # sparseness measure used for adjustment
        "sparsity_gini": gini_sparsity(y),                     # descriptive only (not used for adjustment)
        "test_r2_sparsity_adjusted": test_r2_adjusted,         # adjusted to the mean loading sum
        "sparsity_adjustment_slope": slope,                    # R2 change per unit loading sum
        "alpha_median_cv": np.median(alpha_flat, axis=0),
        "alpha_frac_at_lower_edge": np.mean(alpha_flat == alphas[0], axis=0),
        "alpha_frac_at_upper_edge": np.mean(alpha_flat == alphas[-1], axis=0),
        "best_lambda_full_fit": alpha_full,
        "n_splits": n_splits,
        "n_repeats": n_repeats,
    })
    df.to_csv(outname, index=False)

    # Out-of-fold predictions for the paired statistics (Fig5_dim_decoding_signifcance.py)
    sse_mean = ((preds - y) ** 2).sum(axis=1).mean(axis=0)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    if not np.allclose(1 - sse_mean / sst, test_r2, rtol=1e-10, atol=1e-10):
        raise ValueError(f"Saved predictions do not reproduce test_r2 for {outname}.")
    np.savez_compressed(
        os.path.splitext(outname)[0] + "_heldout_predictions.npz",
        y_true=y,
        y_pred_repeats=preds,                 # (n_repeats, n_objects, n_dims) out-of-fold predictions
        y_pred=preds.mean(axis=0),            # convenience only; R2 is NOT computed from this average
        fold_ids=fold_ids,
        chosen_alphas=chosen_alphas,
        alphas=alphas,
        test_idx=np.arange(n_objects),        # every object is held out (once per repetition)
        object_words=np.asarray(words),
        dim_indices=np.arange(n_dims),
        dim_labels=labels["dim_label"].to_numpy(dtype=str),
        dim_labels_short=labels["dim_label_short"].to_numpy(dtype=str),
        test_r2=test_r2,
        test_r2_per_repeat=r2_per_repeat,
        n_splits=n_splits,
        n_repeats=n_repeats,
    )
    print(f"{os.path.basename(outname)}: mean R2 = {test_r2.mean():.4f} "
          f"(repeat range {r2_per_repeat.mean(1).min():.4f}-{r2_per_repeat.mean(1).max():.4f}); "
          f"alpha at upper edge in {np.mean(alpha_flat == alphas[-1]):.1%} of fits")

  
def _zscore_columns(matrix, eps=1e-12):
    matrix = np.asarray(matrix, dtype=float)
    mean = np.mean(matrix, axis=0, keepdims=True)
    std = np.std(matrix, axis=0, ddof=1, keepdims=True)
    std = np.where(std < eps, np.nan, std)  # avoid divide-by-zero; yields nan corr if constant column
    return (matrix - mean) / std


def _corr_matrix(y_matrix, x_matrix):
    """
    Returns corr_matrix with shape (n_y_dims, n_x_dims) using Pearson correlation.
    """
    y_z = _zscore_columns(y_matrix)
    x_z = _zscore_columns(x_matrix)

    n = y_z.shape[0]
    corr = (y_z.T @ x_z) / (n - 1)
    return corr
 
def correlate_y_with_x(y, x, y_labels, outname, x_labels=None):
    """
    For each y-dimension, find two train-selected x-dimensions:

    1) ABS MATCH:
       x-dim with maximum absolute train correlation

    2) POSITIVE MATCH:
       x-dim with maximum strictly positive train correlation
       (if none exists, results are saved as NaN / empty)

    Then evaluate both selected (y_dim, x_dim) pairs on TEST.

    Saves a csv with both selections and their train/test correlations.
    """

    # split
    x_train, y_train, x_test, y_test, train_idx, test_idx = make_train_test_split(
        x_matrix=x,
        y_matrix=y,
        test_size=0.2,
        random_state=0,
    )

    # full correlation matrices
    corr_train = _corr_matrix(y_train, x_train)   # shape: (n_y_dims, n_x_dims)
    corr_test = _corr_matrix(y_test, x_test)

    n_y = corr_train.shape[0]
    y_dim = np.arange(n_y)

    # ------------------------------------------------------------
    # 1) BEST ABSOLUTE CORRELATION
    # ------------------------------------------------------------
    abs_corr_train = np.abs(corr_train)
    best_abs_x_dim = np.nanargmax(abs_corr_train, axis=1)

    best_abs_corr_train_signed = corr_train[y_dim, best_abs_x_dim]
    best_abs_corr_train = np.abs(best_abs_corr_train_signed)
    best_abs_corr_test_signed = corr_test[y_dim, best_abs_x_dim]
    best_abs_corr_test = np.abs(best_abs_corr_test_signed)

    # ------------------------------------------------------------
    # 2) BEST POSITIVE CORRELATION (STRICTLY > 0)
    # ------------------------------------------------------------
    pos_mask = corr_train > 0
    has_positive = np.any(pos_mask, axis=1)

    # fill with NaN so rows without positive values can be detected
    pos_corr_train = np.where(pos_mask, corr_train, np.nan)

    best_pos_x_dim = np.full(n_y, -1, dtype=int)
    best_pos_corr_train = np.full(n_y, np.nan, dtype=float)
    best_pos_corr_test = np.full(n_y, np.nan, dtype=float)

    rows_with_positive = np.where(has_positive)[0]
    if len(rows_with_positive) > 0:
        best_pos_x_dim_valid = np.nanargmax(pos_corr_train[rows_with_positive], axis=1)
        best_pos_x_dim[rows_with_positive] = best_pos_x_dim_valid

        best_pos_corr_train[rows_with_positive] = corr_train[
            rows_with_positive,
            best_pos_x_dim_valid
        ]
        best_pos_corr_test[rows_with_positive] = corr_test[
            rows_with_positive,
            best_pos_x_dim_valid
        ]

    # ------------------------------------------------------------
    # LABELS
    # ------------------------------------------------------------
    y_dim_label = y_labels["dim_label"].to_numpy()
    y_dim_label_short = y_labels["dim_label_short"].to_numpy()
    y_dim_color = y_labels["col_d66"].to_numpy()

    if x_labels is not None:
        x_dim_label = x_labels["dim_label"].to_numpy()
        x_dim_label_short = x_labels["dim_label_short"].to_numpy()

        # abs-selected labels
        best_abs_x_label = x_dim_label[best_abs_x_dim]
        best_abs_x_label_short = x_dim_label_short[best_abs_x_dim]

        # positive-selected labels
        best_pos_x_label = np.full(n_y, "", dtype=object)
        best_pos_x_label_short = np.full(n_y, "", dtype=object)

        valid = best_pos_x_dim >= 0
        best_pos_x_label[valid] = x_dim_label[best_pos_x_dim[valid]]
        best_pos_x_label_short[valid] = x_dim_label_short[best_pos_x_dim[valid]]
    else:
        best_abs_x_label = np.array([""] * n_y, dtype=object)
        best_abs_x_label_short = np.array([""] * n_y, dtype=object)
        best_pos_x_label = np.array([""] * n_y, dtype=object)
        best_pos_x_label_short = np.array([""] * n_y, dtype=object)

    # save index as float so missing values can be stored as NaN
    best_pos_x_dim_out = best_pos_x_dim.astype(float)
    best_pos_x_dim_out[best_pos_x_dim_out < 0] = np.nan

    df = pd.DataFrame(
        {
            "dim_label": y_dim_label,
            "dim_label_short": y_dim_label_short,
            "dim_color": y_dim_color,

            # best absolute match
            "best_abs_x_dim_index": best_abs_x_dim,
            "best_abs_x_dim_label": best_abs_x_label,
            "best_abs_x_dim_label_short": best_abs_x_label_short,
            "best_abs_corr_train_signed": best_abs_corr_train_signed,
            "best_abs_corr_train": best_abs_corr_train,
            "best_abs_corr_test_signed": best_abs_corr_test_signed,
            "best_abs_corr_test": best_abs_corr_test,

            # best positive match
            "best_pos_x_dim_index": best_pos_x_dim_out,
            "best_pos_x_dim_label": best_pos_x_label,
            "best_pos_x_dim_label_short": best_pos_x_label_short,
            "best_pos_corr_train": best_pos_corr_train,
            "best_pos_corr_test": best_pos_corr_test,
        }
    )

    df.to_csv(outname, index=False)
   
  
def run_comparison(y, x, y_labels, outpath, x_labels=None):
    # outpath is a full path ending in .csv
    outdir = os.path.dirname(outpath)
    base = os.path.basename(outpath)  # e.g., "i46_from_w21.csv"

    corr_path = pjoin(outdir, f"correlate_{base}")
    ridge_path = pjoin(outdir, f"ridge_predict_{base}")

    if RUN_CORRELATION:
        correlate_y_with_x(y, x, y_labels, corr_path, x_labels=x_labels)
    if RUN_SINGLE_SPLIT:
        predict_y_from_X(y, x, y_labels, ridge_path)
    if RUN_REPEATED_CV:
        os.makedirs(cvdir, exist_ok=True)
        predict_y_from_X_repeated_cv(y, x, y_labels, pjoin(cvdir, f"ridge_predict_{base}"))

# predict each i46 dimension from all w21--------------------------
outname = pjoin(resdir, "i46_from_w21.csv")
run_comparison(i46, w21, labs_i46, outname)
    
#predict each w21 dimension from all i46--------------------------
outname = pjoin(resdir, "w21_from_i46.csv")
run_comparison(w21, i46, labs_w21, outname)

# ------------ Deconf ------------
outname = pjoin(resdir, "i46_from_Deconf.csv")
run_comparison(i46, sense, labs_i46, outname)
    
outname = pjoin(resdir, "w21_from_Deconf.csv")
run_comparison(w21, sense, labs_w21, outname)


#------------ DINO ------------
outname = pjoin(resdir, "w21_from_dino.csv")
run_comparison(w21, dino, labs_w21, outname)

outname = pjoin(resdir, "i46_from_dino.csv")
run_comparison(i46, dino, labs_i46, outname)


# ------------ OpenAI image caption embedding ------------
outname = pjoin(resdir, "w21_from_openai-captions.csv")
run_comparison(w21, text, labs_w21, outname)

outname = pjoin(resdir, "i46_from_openai-captions.csv")
run_comparison(i46, text, labs_i46, outname)

# ------------ Combination of models ------------
combi = np.hstack([sense, dino])
outname = pjoin(resdir, "w21_from_combi-dino-deconf.csv")
run_comparison(w21, combi, labs_w21, outname)

outname = pjoin(resdir, "i46_from_combi-dino-deconf.csv")
run_comparison(i46, combi, labs_i46, outname)





