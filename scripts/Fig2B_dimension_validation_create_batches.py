"""
Create the stimulus batches for the dimension-label validation (Fig. 2B).

Each dimension is validated with 50 object nouns:
- 20 core concepts shared across all dimensions (taken, but adapted, from Hebart et al. 2020)
- 30 additional concepts per dimension that evenly span the distribution of that dimension

The script
1. selects the 50 object words per dimension (20 core + 30 evenly sampled)
2. creates the batches (HITs of 10 words) for the online rating task

The three instruction examples per dimension (bottom / middle / top) were chosen
manually and entered into the example_* columns of the batch files.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import os
import random
from os.path import join as pjoin
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import labelled_weights_w21_path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
rootdir = str(ROOT)
datadir = pjoin(rootdir, "experiments/dim_label_validation")
sampled_dir = pjoin(datadir, "sampled_concepts_n50")
batch_dir = pjoin(datadir, "batches")

os.makedirs(sampled_dir, exist_ok=True)
os.makedirs(batch_dir, exist_ok=True)


# --------------------------------------------------------------------------- #
# 1) Select 50 words per dimension
# --------------------------------------------------------------------------- #
def allocate_even_counts(bin_sizes, n_samples):
    """
    Allocate n_samples across bins as evenly as possible,
    while respecting available items per bin.

    Parameters
    ----------
    bin_sizes : pd.Series
        Index = bin labels, values = number of available items in each bin.
    n_samples : int

    Returns
    -------
    allocation : pd.Series
        Target sample count per bin.
    """
    allocation = pd.Series(0, index=bin_sizes.index, dtype=int)

    remaining = int(n_samples)
    open_bins = set(bin_sizes.index.tolist())

    while remaining > 0 and len(open_bins) > 0:
        per_bin = max(1, remaining // len(open_bins))

        progressed = False
        for current_bin in list(open_bins):
            capacity_left = bin_sizes.loc[current_bin] - allocation.loc[current_bin]
            if capacity_left <= 0:
                open_bins.remove(current_bin)
                continue

            add_n = min(per_bin, capacity_left, remaining)
            if add_n > 0:
                allocation.loc[current_bin] += add_n
                remaining -= add_n
                progressed = True

            if allocation.loc[current_bin] >= bin_sizes.loc[current_bin]:
                open_bins.remove(current_bin)

            if remaining == 0:
                break

        if not progressed:
            break

    return allocation


def sample_factor_with_forced_concepts(
    scores_df,
    factor_col,
    forced_concepts,
    n_samples,
    item_col="Word",
    n_bins=10,
    random_state=42,
    fail_if_forced_breaks_balance=False,
):
    """
    Sample concepts for one factor while always including the forced concepts
    and always returning exactly n_samples rows.

    The bin distribution is treated as a preference, not a hard constraint.
    If forced concepts make the distribution uneven, the function still returns
    a valid sample of exactly n_samples.

    Parameters
    ----------
    scores_df : pd.DataFrame
        Must contain item_col and factor_col.
    factor_col : str
        Factor column name, e.g. 'd1'.
    forced_concepts : list[str]
        Concepts that must always be included.
    n_samples : int
        Total sample size including forced concepts.
    item_col : str
        Name of concept column.
    n_bins : int
        Number of quantile bins used for stratification.
    random_state : int
        Random seed.
    fail_if_forced_breaks_balance : bool
        If True, raise when the forced concepts alone exceed the target count of a bin.
        If False, the imbalance is allowed.

    Returns
    -------
    sampled_df : pd.DataFrame
        Final sampled concepts, sorted by factor score.
    diagnostics : dict
        Information about bins and allocations.
    """
    rng = np.random.default_rng(random_state)

    working_df = scores_df[[item_col, factor_col]].copy()
    working_df = working_df.dropna(subset=[factor_col]).drop_duplicates(subset=[item_col]).copy()

    forced_concepts = list(dict.fromkeys(forced_concepts))

    if len(forced_concepts) > n_samples:
        raise ValueError(
            f"You requested n_samples={n_samples}, but there are "
            f"{len(forced_concepts)} forced concepts. "
            "You cannot include all forced concepts and still sample fewer rows."
        )

    available_concepts = set(working_df[item_col].tolist())
    missing_forced = sorted(set(forced_concepts) - available_concepts)
    if len(missing_forced) > 0:
        raise ValueError(
            "These forced concepts were not found in scores_df: "
            + ", ".join(missing_forced)
        )

    # Create bins on the full factor distribution
    try:
        working_df["bin"] = pd.qcut(
            working_df[factor_col],
            q=min(n_bins, working_df[factor_col].nunique()),
            duplicates="drop"
        )
    except ValueError:
        working_df["bin"] = pd.cut(
            working_df[factor_col],
            bins=min(n_bins, max(2, int(np.sqrt(len(working_df))))),
            include_lowest=True
        )

    bin_sizes = working_df["bin"].value_counts().sort_index()
    target_per_bin = allocate_even_counts(bin_sizes, n_samples)

    # Mark forced concepts
    working_df["is_forced"] = working_df[item_col].isin(forced_concepts)

    forced_df = working_df[working_df["is_forced"]].copy()
    non_forced_df = working_df[~working_df["is_forced"]].copy()

    forced_per_bin = (
        forced_df["bin"]
        .value_counts()
        .sort_index()
        .reindex(bin_sizes.index, fill_value=0)
    )

    overfull_bins = forced_per_bin[forced_per_bin > target_per_bin]
    if len(overfull_bins) > 0 and fail_if_forced_breaks_balance:
        details_df = pd.DataFrame({
            "target_per_bin": target_per_bin,
            "forced_per_bin": forced_per_bin
        })
        raise ValueError(
            "Forced concepts break the balanced bin allocation for this factor.\n"
            f"Factor: {factor_col}\n\n"
            f"{details_df.loc[overfull_bins.index].to_string()}\n\n"
            "You must do at least one of these:\n"
            "- increase n_samples\n"
            "- reduce the forced concept list\n"
            "- reduce the number of bins\n"
            "- allow imbalance for this factor"
        )

    # Start with all forced concepts
    sampled_parts = []
    if len(forced_df) > 0:
        sampled_parts.append(forced_df)

    remaining_slots = n_samples - len(forced_df)

    if remaining_slots > 0:
        # Soft target: bins below their original target get priority,
        # but we do not insist on perfect balance.
        remaining_target_per_bin = (target_per_bin - forced_per_bin).clip(lower=0)
        remaining_pool_df = non_forced_df.copy()

        # First pass: fill bins according to remaining target preference
        for current_bin, preferred_n in remaining_target_per_bin.sort_values(ascending=False).items():
            if remaining_slots <= 0:
                break
            if preferred_n <= 0:
                continue

            candidates_df = remaining_pool_df[remaining_pool_df["bin"] == current_bin]
            if len(candidates_df) == 0:
                continue

            take_n = min(int(preferred_n), int(remaining_slots), len(candidates_df))
            chosen_idx = rng.choice(candidates_df.index.to_numpy(), size=take_n, replace=False)

            sampled_parts.append(candidates_df.loc[chosen_idx])
            remaining_pool_df = remaining_pool_df.drop(index=chosen_idx)
            remaining_slots -= take_n

        # Second pass: if still short, fill from anywhere
        if remaining_slots > 0 and len(remaining_pool_df) > 0:
            take_n = min(int(remaining_slots), len(remaining_pool_df))
            chosen_idx = rng.choice(remaining_pool_df.index.to_numpy(), size=take_n, replace=False)
            sampled_parts.append(remaining_pool_df.loc[chosen_idx])

    sampled_df = pd.concat(sampled_parts, axis=0)

    # Safety check: this should not happen unless input data are inconsistent
    if len(sampled_df) != n_samples:
        raise ValueError(
            f"Sampled {len(sampled_df)} unique concepts, "
            f"but n_samples={n_samples} was requested."
        )

    sampled_df = sampled_df.sort_values(by=factor_col).reset_index(drop=True)

    sampled_per_bin = (
        sampled_df["bin"]
        .value_counts()
        .sort_index()
        .reindex(bin_sizes.index, fill_value=0)
    )

    diagnostics = {
        "factor_col": factor_col,
        "n_total_available": len(working_df),
        "n_forced": len(forced_df),
        "n_sampled": len(sampled_df),
        "bin_sizes": bin_sizes,
        "target_per_bin": target_per_bin,
        "forced_per_bin": forced_per_bin,
        "sampled_per_bin": sampled_per_bin,
    }

    return sampled_df, diagnostics


def plot_factor_sampling_distribution(
    scores_df,
    sampled_df,
    factor_col,
    item_col="word",
    forced_col="is_forced",
    label=None,
    figsize=(14, 4),
):
    """
    Plot all objects along one factor dimension and highlight the sampled objects,
    to visually check that the sample spans the dimension.

    Parameters
    ----------
    scores_df : pd.DataFrame
        Full dataframe containing all objects and factor scores.
    sampled_df : pd.DataFrame
        Output of sample_factor_with_forced_concepts.
    factor_col : str
        Factor column to plot, e.g. 'd1'.
    item_col : str
        Object/concept column name.
    forced_col : str
        Column in sampled_df indicating forced objects.
    label : str or None
        Optional human-readable factor label for the title.
    figsize : tuple
        Figure size.

    Returns
    -------
    fig, ax
    """
    all_df = scores_df[[item_col, factor_col]].dropna().drop_duplicates(subset=[item_col]).copy()

    # Sort all objects by factor score so x-position reflects rank along the dimension
    all_df = all_df.sort_values(factor_col).reset_index(drop=True)
    all_df["plot_x"] = np.arange(len(all_df))

    # Mark sampled and forced objects inside the full dataframe
    all_df["is_sampled"] = all_df[item_col].isin(set(sampled_df[item_col]))
    if forced_col in sampled_df.columns:
        forced_items = set(sampled_df.loc[sampled_df[forced_col], item_col])
        all_df["is_forced"] = all_df[item_col].isin(forced_items)
    else:
        all_df["is_forced"] = False

    fig, ax = plt.subplots(figsize=figsize)

    # All objects in background
    ax.scatter(all_df["plot_x"], all_df[factor_col], s=18, alpha=0.35, label="All objects")

    # Non-forced sampled objects
    sampled_non_forced_df = all_df[all_df["is_sampled"] & ~all_df["is_forced"]]
    if len(sampled_non_forced_df) > 0:
        ax.scatter(
            sampled_non_forced_df["plot_x"],
            sampled_non_forced_df[factor_col],
            s=55,
            alpha=0.95,
            label="Sampled"
        )

    # Forced sampled objects
    sampled_forced_df = all_df[all_df["is_forced"]]
    if len(sampled_forced_df) > 0:
        ax.scatter(
            sampled_forced_df["plot_x"],
            sampled_forced_df[factor_col],
            s=80,
            marker="D",
            alpha=0.95,
            label="Forced sampled"
        )

    title = factor_col if label is None else f"{factor_col} ({label})"
    ax.set_title(title)
    ax.set_xlabel("Objects sorted by factor score")
    ax.set_ylabel("Factor score")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    return fig, ax


scores = pd.read_csv(labelled_weights_w21_path())  # word, order, d1-d50
core_concepts = pd.read_csv(pjoin(datadir, "example_objects_core20.csv"))["Word"].tolist()  # core 20 concepts
dim_labels = pd.read_csv(pjoin(rootdir, "results/dim_labels_w21_edit.csv"))

earlier_dims = ["d1", "d2", "d15", "d35", "d24"]  # sampled in an earlier batch
all_dims = [f"d{i}" for i in range(1, 51)]
remaining_dims = [dim for dim in all_dims if dim not in earlier_dims]

for cur_dim in remaining_dims:

    cur_label = dim_labels["dim_label"][dim_labels.spose50 == cur_dim].values[0]

    sampled_df, diagnostics = sample_factor_with_forced_concepts(
        scores_df=scores,
        factor_col=cur_dim,
        forced_concepts=core_concepts,
        n_samples=50,  # total sample size INCLUDING the 20 core concepts
        item_col="word",
        n_bins=10,
        random_state=42,
        fail_if_forced_breaks_balance=False,
    )

    # Visual check of the sampled distribution
    fig, ax = plot_factor_sampling_distribution(
        scores_df=scores,
        sampled_df=sampled_df,
        factor_col=cur_dim,
        item_col="word",
        forced_col="is_forced",
        label=cur_label,
    )
    plt.show()
    plt.close(fig)

    # Check that the sample has 50 words and contains all core concepts
    sampled_words = sampled_df["word"].tolist()
    assert len(sampled_words) == 50, len(sampled_words)
    missing_core = set(core_concepts) - set(sampled_words)
    assert not missing_core, f"{cur_dim}: core concepts missing: {missing_core}"

    sampled_df.to_csv(pjoin(sampled_dir, f"example_concepts_n50_{cur_dim}.csv"))


# --------------------------------------------------------------------------- #
# 2) Create batches
# --------------------------------------------------------------------------- #
# Each batch row is one HIT with n_trials words. The 50 words of a dimension are
# shuffled and split into 50 / n_trials HITs; this is repeated n_repetitions times,
# so every word is rated n_repetitions times.
n_trials = 10  # words per HIT; must divide the 50 concepts evenly
n_repetitions = 20  # ratings per word

batch_dims = [f"d{i}" for i in range(1, 51)]

for cur_dim in batch_dims:

    cur_label = cur_dim
    concepts = pd.read_csv(pjoin(sampled_dir, f"example_concepts_n50_{cur_dim}.csv"))["word"].tolist()

    # checks ----------------------
    if len(concepts) == 0:
        raise ValueError(f"{cur_dim}: concept list is empty.")
    if len(concepts) != len(set(concepts)):
        raise ValueError(f"{cur_dim}: concept list contains duplicate concepts.")
    if len(concepts) % n_trials != 0:
        raise ValueError(
            f"{cur_dim}: number of concepts ({len(concepts)}) is not divisible by n_trials ({n_trials})."
        )
    # -------------------------------

    random.seed(5)
    rows = []
    for repetition in range(n_repetitions):
        shuffled_concepts = random.sample(concepts, k=len(concepts))

        for hit, start in enumerate(range(0, len(shuffled_concepts), n_trials)):
            items = shuffled_concepts[start:start + n_trials]

            # checks ----------------------
            if len(items) != n_trials:
                raise RuntimeError(
                    f"{cur_dim}, repetition {repetition}, hit {hit}: "
                    f"expected {n_trials} items, got {len(items)}."
                )
            if len(items) != len(set(items)):
                raise RuntimeError(
                    f"{cur_dim}, repetition {repetition}, hit {hit}: duplicate concept found within hit."
                )
            # -------------------------------

            rows.append({
                "Word": ", ".join(items),
                "Property": cur_label,
                "example_bottom": "replace",
                "example_middle": "replace",
                "example_top": "replace",
            })

    batch = pd.DataFrame(rows)
    batch.to_csv(pjoin(batch_dir, f"batch_{cur_dim}.csv"), index=False)

    # check that every concept appears exactly n_repetitions times
    counts = pd.Series(
        [word for row in batch["Word"] for word in row.split(", ")]
    ).value_counts()

    if not (counts == n_repetitions).all():
        raise RuntimeError(
            f"{cur_dim}: not every concept appears exactly {n_repetitions} times."
        )
