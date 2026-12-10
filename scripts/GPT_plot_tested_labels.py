"""Plot tested GPT labels, recovering correlations omitted by mapping typos."""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import labelled_weights_w21_path


ratings_dir = (ROOT / "results/GPT5_w21_explore")
output_dir = ratings_dir


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def recover_correlation(label, dimension, weights):
    words = [row["word"] for row in weights]
    run_vectors = {}
    for path in sorted((ratings_dir / "runs_newdims_v3").glob("*.pkl")):
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if payload["feature"].strip() != label:
            continue
        run_index = payload["runIndex"]
        if run_index in run_vectors:
            raise ValueError(f"Duplicate run {run_index} for {label}")
        ratings = payload.get("ratingsMap")
        if ratings is None:
            ratings = {row["concept"]: row["rating"] for row in payload["ratingsList"]}
        values = np.array([ratings.get(word) for word in words], dtype=float)
        run_vectors[run_index] = (values - np.nanmean(values)) / np.nanstd(values)
    if len(run_vectors) != 3:
        raise ValueError(f"Expected three runs for {label}, found {len(run_vectors)}")
    average = np.nanmean(list(run_vectors.values()), axis=0)
    loadings = np.array([row[dimension] for row in weights], dtype=float)
    valid = np.isfinite(average) & np.isfinite(loadings)
    if valid.sum() != 1388:
        raise ValueError(f"Expected 1388 valid object pairs for {label}, found {valid.sum()}")
    return float(np.corrcoef(average[valid], loadings[valid])[0, 1])


def main():
    original = read_csv(ratings_dir / "GPT5_w21_dimwise_correlation_zscores.csv")
    alternatives = read_csv(ratings_dir / "GPT5_w21_dimwise_correlation_newdims_v4_zscores.csv")
    mapping = read_csv(ratings_dir / "GPT_w21_ratings_mapping_newdims_v4.csv")
    weights = sorted(read_csv(labelled_weights_w21_path()), key=lambda row: row["word"])
    correlations = {(row["dim_idx"], row["new_label"]): float(row["pearson_r"]) for row in alternatives}
    recovered = []
    for row in mapping:
        dimension = row["dim_idx"]
        # Match mapping entries to the actual feature names saved in run payloads.
        label = row["new_label"].strip().rstrip('"')
        key = (dimension, label)
        if key not in correlations:
            correlations[key] = recover_correlation(label, dimension, weights)
            recovered.append((dimension, label, correlations[key]))

    labels = []
    values = []
    winners = []
    dimensions = []
    for index, row in enumerate(original, start=1):
        dimension = f"d{index}"
        candidates = [(row["dimension"], float(row["pearson_r"]))]
        candidates.extend((label, value) for (dim, label), value in correlations.items() if dim == dimension)
        best_value = max(value for label, value in candidates)
        for label, value in candidates:
            labels.append(f"{dimension}: {label}")
            values.append(value)
            winners.append(value == best_value)
            dimensions.append(index)

    if len(original) != 50 or len(labels) != 78 or len(set(labels)) != 78:
        raise ValueError("Expected 50 dimensions and 78 distinct tested labels")
    if len(recovered) != 3 or sum(winners) != 50 or not np.isfinite(values).all():
        raise ValueError("Unexpected missing correlations, winners, or nonfinite values")

    values = np.array(values)
    dimensions = np.array(dimensions)
    plotted_count = 0
    for first_dim, last_dim in ((1, 25), (26, 50)):
        indices = np.flatnonzero((dimensions >= first_dim) & (dimensions <= last_dim))
        positions = []
        next_position = 0.0
        for offset, index in enumerate(indices):
            if offset and dimensions[index] != dimensions[indices[offset - 1]]:
                next_position += 1.6
            positions.append(next_position)
            next_position += 1.0

        figure, axis = plt.subplots(figsize=(26, 13), facecolor="white")
        axis.set_facecolor("white")
        bars = axis.bar(positions, values[indices], width=0.85, color="gray", zorder=3)
        axis.set_xticks(positions)
        axis.set_xticklabels([labels[index] for index in indices], rotation=45, ha="right", rotation_mode="anchor", fontsize=13)
        axis.set_xlim(positions[0] - 0.75, positions[-1] + 0.75)
        axis.set_ylim(0, 1)
        axis.set_yticks(np.arange(0, 1.01, 0.1))
        axis.tick_params(axis="y", labelsize=22)
        axis.set_ylabel("Pearson correlation with dimension loadings (r)", fontsize=13)
        axis.set_xlabel("Dimension and tested label", fontsize=13)
        axis.set_title(f"GPT ratings: all tested labels for dimensions d{first_dim}–d{last_dim}")
        axis.grid(False)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        figure.tight_layout()
        if len(bars) != len(indices) or len(set(dimensions[indices])) != 25:
            raise ValueError("Expected one bar per label and 25 dimensions per plot")
        plotted_count += len(bars)
        for suffix in ("png", "pdf"):
            output_path = output_dir / f"GPT_plot_tested_labels_d{first_dim}_d{last_dim}.{suffix}"
            figure.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white", transparent=False)
            print(f"Saved {output_path}")
        plt.close(figure)
        print(f"Verified {len(bars)} bars for dimensions d{first_dim}–d{last_dim}.")
    if plotted_count != 78:
        raise ValueError(f"Expected 78 plotted labels, found {plotted_count}")
    print(f"Verified {len(labels)} labels across {len(original)} dimensions.")
    for dimension, label, value in recovered:
        print(f"Recovered {dimension}: {label}: r={value:.6f}")


if __name__ == "__main__":
    main()
