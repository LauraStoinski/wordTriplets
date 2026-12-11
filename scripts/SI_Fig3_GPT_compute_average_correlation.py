"""Summarize the GPT-5 label correlation for each of the 50 dimensions (Supplementary Fig. 3).

For each dimension, the highest correlation among all tested labels (original + revised candidates) is
selected; ties retain the original label. Correlations are computed from the merged GPT-5 ratings by
SI_Fig3_GPT_correlate_labels.label_correlations (all 3 runs per label).
"""

import numpy as np

from SI_Fig3_GPT_correlate_labels import label_correlations

N_CANDIDATES_EXPECTED = 78  # 50 original + 28 revised labels


def main():
    correlations = label_correlations()
    if correlations["dimension"].nunique() != 50:
        raise ValueError(f"Expected 50 dimensions, found {correlations['dimension'].nunique()}")
    if len(correlations) != N_CANDIDATES_EXPECTED:
        raise ValueError(f"Expected {N_CANDIDATES_EXPECTED} tested label candidates, found {len(correlations)}")
    if not (np.isfinite(correlations["pearson_r"]).all() and (correlations["pearson_r"].abs() < 1).all()):
        raise ValueError("Nonfinite correlation or correlation outside (-1, 1)")

    # Rows are ordered with the original label first, so idxmax keeps it in case of ties
    selected = correlations.loc[correlations.groupby("dimension", sort=False)["pearson_r"].idxmax()]
    values = selected["pearson_r"].to_numpy()
    fisher_z = np.arctanh(values)

    print("dimension\tselected_label\tpearson_r")
    for row in selected.itertuples():
        print(f"{row.dimension}\t{row.label}\t{row.pearson_r:.6f}")
    print(f"\nDimensions: {len(selected)}")
    print(f"Tested label candidates: {len(correlations)}")
    print(f"Fisher-z-averaged correlation (back-transformed r): {np.tanh(fisher_z.mean()):.6f}")
    print(f"Sample SD_r (original correlations, ddof=1): {values.std(ddof=1):.6f}")
    print(f"Sample SD_z (Fisher-transformed correlations, ddof=1): {fisher_z.std(ddof=1):.6f}")
    print(f"Minimum r: {values.min():.6f}")
    print(f"Maximum r: {values.max():.6f}")


if __name__ == "__main__":
    main()
