"""Correlate GPT feature ratings with SPoSE dimension loadings, label by label.

MODE = "explore":
    Reads a mapping CSV with one row per tested label: the tested (GPT-rated) label is in
    NEW_LABEL_COL, the latent dimension it was tested for (e.g. "d1", "d33") is in DIM_COL.
    The dimension's current label is looked up in results/dim_labels_w21_edit.csv
    ("spose50" -> "dim_label") for reporting only.

MODE = "final":
    The GPT-rated labels are the "dim_label" entries of results/dim_labels_w21_edit.csv
    themselves, so the dimension number is read from "spose50" in the same row.

In both modes, every rating run of a label is z-scored over objects, the selected runs are averaged, and the
average is correlated (Pearson) with the loadings column of that dimension in
results/labels_weights_w21.csv (see utils.labelled_weights_w21_path). Results are written to a CSV and printed.
Run selection:
    - explore: always averages all runs.
    - final:   set by RUN_SELECTION. "all" (default) averages all runs; "first" uses only the
               first (lowest-index valid) run per label.
    Whenever all runs are averaged, exactly n_runs_expected (3) valid runs per label are required.

Each label is correlated twice:
    - over all objects (n = 1388)                     -> output_path
    - over the 50 sampled objects of its dimension    -> output_path_n50
      (word lists from SAMPLED_DIR/example_concepts_n50_d<k>.csv; files starting with
      "deprecated" are ignored). The subset uses the same run-averaged ratings as the
      full correlation; only the objects entering the correlation differ.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils import labelled_weights_w21_path

MODE = "final"  # "explore" or "final"
RUN_SELECTION = "all"  # final mode only: "all" (average all runs, default) or "first" (lowest run index per label)
n_runs_expected = 3  # number of runs required per label whenever all runs are averaged

rootdir = ROOT
results_dir = rootdir / "results"
dim_labels_path = results_dir / "dim_labels_w21_edit.csv"
weights_path = labelled_weights_w21_path()  # word, order, d1-d50
SAMPLED_DIR = rootdir / "experiments" / "dim_label_validation" / "sampled_concepts_n50"
n_sampled_expected = 50

if MODE == "explore":
    run_selection = "all"
    mapping_path = results_dir / "GPT5_w21_explore" / "GPT_w21_ratings_mapping.csv" # manually create a csv holding the tested dimensions and the latent dimensions name (e.g. d1 or d33)
    runs_dir = results_dir / "GPT5_w21_explore" / "runs_newdims_v3"
    output_path = results_dir / "GPT5_w21_explore" / "GPT5_w21_label_correlations_explore.csv"
elif MODE == "final":
    run_selection = RUN_SELECTION
    mapping_path = None
    runs_dir = results_dir / "GPT5_w21_final" / "runs"
    output_path = results_dir / "GPT5_w21_final" / "GPT5_w21_label_correlations_final.csv"
else:
    raise ValueError(f"unknown MODE: {MODE}")
output_path_n50 = output_path.with_name(output_path.stem + "_n50" + output_path.suffix)

# Explore mapping columns
NEW_LABEL_COL = "new_dim"  # tested (GPT-rated) label
DIM_COL = "dim_idx"  # latent dimension number, e.g. d1, d33


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def clean_label(label):
    # Mapping files can carry stray whitespace or a trailing quote.
    return str(label).strip().rstrip('"').strip()


def load_run_vectors(words):
    """Return {feature_label: {run_index: z-scored rating vector aligned to words}}."""
    run_vectors = defaultdict(dict)
    paths = sorted(runs_dir.glob("*.pkl"))
    if not paths:
        raise FileNotFoundError(f"no run files found in {runs_dir}")
    for path in paths:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        label = clean_label(payload["feature"])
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


def load_sampled_words(words):
    """Return {dimension: [50 sampled words]} from SAMPLED_DIR, ignoring deprecated files."""
    word_set = set(words)
    sampled = {}
    for path in sorted(SAMPLED_DIR.glob("*.csv")):
        if path.name.startswith("deprecated"):
            continue
        dimension = path.stem.rsplit("_", 1)[-1]  # example_concepts_n50_d33 -> d33
        if dimension in sampled:
            raise ValueError(f"More than one sampled-concepts file for {dimension} in {SAMPLED_DIR}")
        sampled_words = [row["word"].strip() for row in read_csv(path)]
        unknown = [w for w in sampled_words if w not in word_set]
        if unknown:
            raise ValueError(f"{path.name}: words not in {weights_path.name}: {unknown[:10]}")
        if len(sampled_words) != n_sampled_expected or len(set(sampled_words)) != n_sampled_expected:
            raise ValueError(f"{path.name}: expected {n_sampled_expected} unique words, found {len(set(sampled_words))}")
        sampled[dimension] = sampled_words
    expected_dims = {f"d{index}" for index in range(1, 51)}
    if set(sampled) != expected_dims:
        raise ValueError(f"Sampled-concepts files missing for {sorted(expected_dims - set(sampled))}")
    return sampled


def correlate(average, loadings, mask, dimension, gpt_label, subset_name):
    valid = mask & np.isfinite(average) & np.isfinite(loadings)
    if valid.sum() != mask.sum():
        print(f"[WARN] {dimension} '{gpt_label}' ({subset_name}): {mask.sum() - valid.sum()} objects without ratings excluded")
    return float(np.corrcoef(average[valid], loadings[valid])[0, 1]), int(valid.sum())


def save_and_print(results, path, title):
    results.sort(key=lambda row: (int(row["dimension"][1:]), row["gpt_label"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n=== MODE: {MODE} | runs: {run_selection} | {title} ===")
    print("dimension\tgpt_label\tpearson_r")
    for row in results:
        print(f"{row['dimension']}\t{row['gpt_label']}\t{row['pearson_r']:.6f}")
    print(f"Labels correlated: {len(results)} across {len({row['dimension'] for row in results})} dimensions")
    print(f"Saved {path}")


def build_pairs(dim_rows):
    """Return a list of (dimension, dimension_label, gpt_label) to correlate."""
    labels_by_dim = {row["spose50"].strip(): clean_label(row["dim_label"]) for row in dim_rows}
    pairs = []

    if MODE == "final":
        for row in dim_rows:
            pairs.append((row["spose50"].strip(), clean_label(row["dim_label"]), clean_label(row["dim_label"])))
        return pairs

    mapping = read_csv(mapping_path)
    missing_cols = [c for c in (NEW_LABEL_COL, DIM_COL) if c not in mapping[0]]
    if missing_cols:
        raise KeyError(f"mapping {mapping_path.name} lacks columns {missing_cols}; found {list(mapping[0])}")

    errors = []
    for row in mapping:
        gpt_label = clean_label(row[NEW_LABEL_COL])
        dimension = row[DIM_COL].strip()
        if dimension not in labels_by_dim:
            errors.append(f"'{gpt_label}': unknown dimension '{dimension}' (expected d1-d50)")
            continue
        pairs.append((dimension, labels_by_dim[dimension], gpt_label))

    if errors:
        raise ValueError("Could not match mapping rows:\n  " + "\n  ".join(errors))
    return pairs


def main():
    dim_rows = read_csv(dim_labels_path)
    if len(dim_rows) != 50:
        raise ValueError(f"Expected 50 dimensions in {dim_labels_path.name}, found {len(dim_rows)}")

    weights = sorted(read_csv(weights_path), key=lambda row: row["word"])
    words = [row["word"] for row in weights]
    word_index = {word: index for index, word in enumerate(words)}
    sampled_words = load_sampled_words(words)
    run_vectors = load_run_vectors(words)
    all_mask = np.ones(len(words), dtype=bool)

    results_all = []
    results_n50 = []
    for dimension, dimension_label, gpt_label in build_pairs(dim_rows):
        runs = run_vectors.get(gpt_label, {})
        if not runs:
            raise ValueError(f"No valid runs for '{gpt_label}' ({dimension})")
        if run_selection == "all" and len(runs) != n_runs_expected:
            raise ValueError(f"Expected {n_runs_expected} valid runs for '{gpt_label}' ({dimension}), found {len(runs)}")
        if run_selection == "first":
            run_indices = [min(runs)]
        elif run_selection == "all":
            run_indices = sorted(runs)
        else:
            raise ValueError(f"unknown RUN_SELECTION: {run_selection}")
        average = np.nanmean([runs[index] for index in run_indices], axis=0)
        loadings = np.array([row[dimension] for row in weights], dtype=float)

        n50_mask = np.zeros(len(words), dtype=bool)
        n50_mask[[word_index[w] for w in sampled_words[dimension]]] = True

        for results, mask, subset_name in ((results_all, all_mask, "all"), (results_n50, n50_mask, "n50")):
            r, n_objects = correlate(average, loadings, mask, dimension, gpt_label, subset_name)
            results.append({
                "dimension": dimension,
                "dimension_label": dimension_label,
                "gpt_label": gpt_label,
                "pearson_r": r,
                "n_runs": len(run_indices),
                "n_objects": n_objects,
            })

    save_and_print(results_all, output_path, f"all objects (n = {len(words)})")
    save_and_print(results_n50, output_path_n50, f"sampled objects per dimension (n = {n_sampled_expected})")


if __name__ == "__main__":
    main()
