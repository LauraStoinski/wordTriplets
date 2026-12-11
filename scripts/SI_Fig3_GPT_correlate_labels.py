"""Correlate GPT-5 ratings of every tested dimension label with the SPoSE dimension loadings (Supplementary Fig. 3).

Reads results/GPT5_w21_explore/GPT5_ratings.csv (created by SI_Fig3_GPT_merge_runs.py), which holds three
rating runs for each tested label: the original label of each of the 50 word-derived dimensions and the
revised candidate labels. Every run is z-scored over objects, the runs of a label are averaged, and the
average is correlated (Pearson) with the loadings of the dimension the label was tested for
(results/labels_weights_w21.csv, see utils.labelled_weights_w21_path).
Each label is correlated over all objects (n = 1388); the result is written to output_path and printed.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root

import numpy as np
import pandas as pd

from utils import GPT_DIR, gpt_average_zscores, labelled_weights_w21_path

output_path = GPT_DIR / "GPT5_w21_label_correlations.csv"


def label_correlations():
    """Return one row per tested label (dimension, label_set, label, pearson_r, n_objects).

    Rows are sorted by dimension, with the original label first, followed by the revised labels.
    """
    scores = gpt_average_zscores()
    weights = pd.read_csv(labelled_weights_w21_path()).set_index("word")
    if set(scores.index) != set(weights.index):
        raise ValueError("Words of the GPT ratings and of the embedding do not match")
    weights = weights.loc[scores.index]

    rows = []
    for (label_set, dimension, label), values in scores.items():
        values = values.to_numpy(dtype=float)
        loadings = weights[dimension].to_numpy(dtype=float)
        valid = np.isfinite(values) & np.isfinite(loadings)
        if valid.sum() != len(values):
            print(f"[WARN] {dimension} '{label}': {len(values) - valid.sum()} objects without ratings excluded")
        rows.append({
            "dimension": dimension,
            "label_set": label_set,
            "label": label,
            "pearson_r": float(np.corrcoef(values[valid], loadings[valid])[0, 1]),
            "n_objects": int(valid.sum()),
        })

    results = pd.DataFrame(rows)
    sort_keys = pd.DataFrame({"dim": results["dimension"].str[1:].astype(int),
                              "set": (results["label_set"] != "original").astype(int),
                              "label": results["label"]})
    order = sort_keys.sort_values(["dim", "set", "label"]).index
    return results.loc[order].reset_index(drop=True)


def main():
    results = label_correlations()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print("dimension\tlabel_set\tlabel\tpearson_r")
    for row in results.itertuples():
        print(f"{row.dimension}\t{row.label_set}\t{row.label}\t{row.pearson_r:.6f}")
    print(f"Labels correlated: {len(results)} across {results['dimension'].nunique()} dimensions")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
