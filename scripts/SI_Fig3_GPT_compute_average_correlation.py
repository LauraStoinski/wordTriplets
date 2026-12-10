"""Summarize the label correlation for each of 50 dimensions.

MODE = "explore": highest correlation among all tested labels per dimension (original + newdims_v4).
                  Uses the precomputed correlation CSVs, which are based on all (3) runs per label;
                  RUN_SELECTION has no effect here.
MODE = "final":   correlation of the final dim_label per dimension, computed by z-scoring each GPT
                  rating run, averaging the selected runs, and correlating with the dimension loadings.
                  RUN_SELECTION = "all" (default) averages all runs; exactly N_RUNS_EXPECTED (3) runs per
                  label are required. RUN_SELECTION = "first" uses only the first (lowest-index valid) run.
"""

import pickle
from collections import defaultdict

import numpy as np

from GPT_plot_tested_labels import ratings_dir, read_csv, recover_correlation
from utils import labelled_weights_w21_path

MODE = "final"  # "explore" or "final"
RUN_SELECTION = "all"  # final mode only (explore always reflects all runs): "all" (average all runs, default) or "first" (lowest run index per label)
N_RUNS_EXPECTED = 3  # runs required per label when all runs are averaged

results_dir = ratings_dir.parent
final_dir = results_dir / "GPT5_w21_final"
final_runs_dir = final_dir / "runs"
final_labels_path = results_dir / "dim_labels_w21_edit.csv"
weights_path = labelled_weights_w21_path()  # word, order, d1-d50


def load_run_vectors(runs_dir, words):
    """Return {feature_label: {run_index: z-scored rating vector aligned to words}}."""
    run_vectors = defaultdict(dict)
    for path in sorted(runs_dir.glob("*.pkl")):
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        label = payload["feature"].strip()
        run_index = payload["runIndex"]
        if run_index in run_vectors[label]:
            raise ValueError(f"Duplicate run {run_index} for {label}")
        ratings = payload.get("ratingsMap")
        if ratings is None:
            ratings = {row["concept"]: row["rating"] for row in payload["ratingsList"]}
        values = np.array([ratings.get(word) for word in words], dtype=float)
        if not np.isfinite(values).any():
            print(f"[WARN] {path.name}: all ratings missing (anchorError/runError?); run skipped")
            continue
        run_vectors[label][run_index] = (values - np.nanmean(values)) / np.nanstd(values)
    return run_vectors


def compute_final_correlations():
    weights = sorted(read_csv(weights_path), key=lambda row: row["word"])
    words = [row["word"] for row in weights]
    run_vectors = load_run_vectors(final_runs_dir, words)

    selected = []
    run_counts = []
    for row in read_csv(final_labels_path):
        dimension = row["spose50"].strip()
        label = row["dim_label"].strip()
        runs = run_vectors.get(label, {})
        if not runs:
            raise ValueError(f"No valid runs for {dimension} '{label}'")
        if RUN_SELECTION == "first":
            run_indices = [min(runs)]
        elif RUN_SELECTION == "all":
            if len(runs) != N_RUNS_EXPECTED:
                raise ValueError(f"Expected {N_RUNS_EXPECTED} valid runs for {dimension} '{label}', found {len(runs)}")
            run_indices = sorted(runs)
        else:
            raise ValueError(f"unknown RUN_SELECTION: {RUN_SELECTION}")
        run_counts.append(len(run_indices))
        average = np.nanmean([runs[index] for index in run_indices], axis=0)
        loadings = np.array([w[dimension] for w in weights], dtype=float)
        valid = np.isfinite(average) & np.isfinite(loadings)
        if valid.sum() != len(words):
            print(f"[WARN] {dimension} '{label}': {len(words) - valid.sum()} objects without ratings excluded")
        value = float(np.corrcoef(average[valid], loadings[valid])[0, 1])
        selected.append((dimension, label, value))

    if len(selected) != 50:
        raise ValueError(f"Expected 50 dimensions, found {len(selected)}")
    print(f"RUN_SELECTION: {RUN_SELECTION} (runs used per dimension: min {min(run_counts)}, max {max(run_counts)}, "
          f"total {sum(run_counts)})")
    return selected, len(selected)


def compute_explore_correlations():
    original = read_csv(ratings_dir / "GPT5_w21_dimwise_correlation_zscores.csv")
    alternatives = read_csv(ratings_dir / "GPT5_w21_dimwise_correlation_newdims_v4_zscores.csv")
    mapping = read_csv(ratings_dir / "GPT_w21_ratings_mapping_newdims_v4.csv")
    correlations = {(row["dim_idx"], row["new_label"]): float(row["pearson_r"]) for row in alternatives}
    missing = [(row["dim_idx"], row["new_label"].strip().rstrip('"')) for row in mapping]
    missing = [key for key in missing if key not in correlations]
    if missing:
        weights = sorted(read_csv(weights_path), key=lambda row: row["word"])
        for dimension, label in missing:
            correlations[(dimension, label)] = recover_correlation(label, dimension, weights)

    if len(original) != 50:
        raise ValueError(f"Expected 50 dimensions, found {len(original)}")
    if any(dimension not in {f"d{index}" for index in range(1, 51)} for dimension, label in correlations):
        raise ValueError("Alternative correlations contain unexpected dimensions")

    selected = []
    candidate_count = 0
    for index, row in enumerate(original, start=1):
        dimension = f"d{index}"
        candidates = [(row["dimension"], float(row["pearson_r"]))]
        candidates.extend((label, value) for (dim, label), value in correlations.items() if dim == dimension)
        if not all(np.isfinite(value) and -1 < value < 1 for label, value in candidates):
            raise ValueError(f"Nonfinite correlation or correlation outside (-1, 1) for {dimension}")
        # Ties retain the first candidate, with the original label considered first.
        label, value = max(candidates, key=lambda candidate: candidate[1])
        selected.append((dimension, label, value))
        candidate_count += len(candidates)

    if candidate_count != 78:
        raise ValueError(f"Expected 78 tested label candidates, found {candidate_count}")
    return selected, candidate_count


def main():
    if MODE == "explore":
        selected, candidate_count = compute_explore_correlations()
    elif MODE == "final":
        selected, candidate_count = compute_final_correlations()
    else:
        raise ValueError(f"unknown MODE: {MODE}")

    values = np.array([value for dimension, label, value in selected])
    if not (np.isfinite(values).all() and (np.abs(values) < 1).all()):
        raise ValueError("Nonfinite correlation or correlation outside (-1, 1)")
    fisher_z = np.arctanh(values)
    print(f"MODE: {MODE}")
    print("dimension\tselected_label\tpearson_r")
    for dimension, label, value in selected:
        print(f"{dimension}\t{label}\t{value:.6f}")
    print(f"\nDimensions: {len(selected)}")
    print(f"Tested label candidates: {candidate_count}")
    print(f"Fisher-z-averaged correlation (back-transformed r): {np.tanh(fisher_z.mean()):.6f}")
    print(f"Sample SD_r (original correlations, ddof=1): {values.std(ddof=1):.6f}")
    print(f"Sample SD_z (Fisher-transformed correlations, ddof=1): {fisher_z.std(ddof=1):.6f}")
    print(f"Minimum r: {values.min():.6f}")
    print(f"Maximum r: {values.max():.6f}")


if __name__ == "__main__":
    main()
