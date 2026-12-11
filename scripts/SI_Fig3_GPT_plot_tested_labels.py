"""Plot the GPT-5 correlations of all tested labels per dimension (Supplementary Fig. 3).

Correlations are computed from the merged GPT-5 ratings by SI_Fig3_GPT_correlate_labels.label_correlations.
The highest-correlating label of each dimension is the one reported in the Supplementary Material.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from SI_Fig3_GPT_correlate_labels import label_correlations
from utils import GPT_DIR

output_dir = GPT_DIR


def main():
    correlations = label_correlations()
    labels = [f"{row.dimension}: {row.label}" for row in correlations.itertuples()]
    values = correlations["pearson_r"].to_numpy()
    winners = values == correlations.groupby("dimension")["pearson_r"].transform("max").to_numpy()
    dimensions = correlations["dimension"].str[1:].astype(int).to_numpy()

    if correlations["dimension"].nunique() != 50 or len(labels) != 78 or len(set(labels)) != 78:
        raise ValueError("Expected 50 dimensions and 78 distinct tested labels")
    if winners.sum() != 50 or not np.isfinite(values).all():
        raise ValueError("Unexpected winners or nonfinite values")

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
    print(f"Verified {len(labels)} labels across {correlations['dimension'].nunique()} dimensions.")


if __name__ == "__main__":
    main()
