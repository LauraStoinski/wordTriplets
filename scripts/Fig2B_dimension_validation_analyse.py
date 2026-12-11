"""
Participants rated 50 words along dimension labels on the CloudResearch Connect platform.

1. Pre-exclusion
   1.1 Extract the data from the raw Connect files into single-trial format
   1.2 Average ratings across object words
   1.3 Compute Spearman-Brown corrected split-half reliability
   1.4 Correlate the ratings with the latent SPoSE dimension

2. Post-exclusion
   2.1 Identify and exclude participants who likely did not participate conscientiously
       - based on response time (computed, but not used: not an informative criterion)
       - based on strong deviation from the median response of the other participants
   2.2 Average ratings across object words
   2.3 Compute Spearman-Brown corrected split-half reliability
   2.4 Correlate the ratings with the latent SPoSE dimension and the GPT ratings
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import re
from pathlib import Path

import pandas as pd

from utils_connect import (
    aggregate_across_words,
    compute_hit_deviation_scores,
    compute_split_half_reliability,
    correlate_gpt_dim,
    correlate_real_dim,
    flag_fast_hits,
    flag_hit_deviation_scores,
    prepro_data,
)

# --------------------------------------------------------------------------- #
# Paths and parameters
# --------------------------------------------------------------------------- #
RESULTS_DIR = (ROOT / "experiments/dim_label_validation/results")
RAW_DIR = RESULTS_DIR / "raw" / "unanalized"
PRE_DIR = RESULTS_DIR / "pre_exclusion"
POST_DIR = RESULTS_DIR / "post_exclusion"
CHEATER_LIST_PATH = RESULTS_DIR / "cheater_list.csv"

STEP1_WEIGHTS = [1.2, 1.0, 0.8, 0.6]
N_SPLITS = 1000
RANDOM_STATE = 42

# Statuses of Connect submissions that are dropped before preprocessing.
# "Manually_flagged_by_LS": happened once in d49, a worker submitted without results.
EXCLUDED_STATUSES = ["Returned", "Manually_flagged_by_LS"]

# Raw file names end in e.g. "_d30.csv" or "_d30_round2.csv".
RAW_NAME_PATTERN = re.compile(r"_(d\d+)(?:_(round\d+))?$")
# Preprocessed files, e.g. "1a_ratings_d30_preexclusion.csv",
# "1a_ratings_d46_round2_preexclusion.csv".
PRE_NAME_PATTERN = re.compile(r"^1a_ratings_(d(\d+)(?:_round(\d+))?)_preexclusion\.csv$")

AGGREGATE_COLUMNS = [
    "step1_weighted_score",
    "step1_RT",
    "step2_rating",
    "step2_RT",
]


# --------------------------------------------------------------------------- #
# 1. Pre-exclusion
# --------------------------------------------------------------------------- #
def parse_raw_filename(path):
    """Return (dim_nr, dim_label), e.g. ("d30", "d30_round2"), from a raw Connect file."""
    match = RAW_NAME_PATTERN.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot parse dimension from raw file name: {path.name}")
    dim_nr, round_nr = match.groups()
    dim_label = f"{dim_nr}_{round_nr}" if round_nr else dim_nr
    return dim_nr, dim_label


def analyse_pre_exclusion(raw_path):
    dim_nr, dim_label = parse_raw_filename(raw_path)
    print(f"\n===== Pre-exclusion: {dim_label} ({raw_path.name}) =====")

    df_all = pd.read_csv(raw_path)
    df_all = df_all.loc[~df_all["Status"].isin(EXCLUDED_STATUSES)]

    # 1.1 + 1.2: single-trial format and word averages (saved as 1a / 1b)
    word_summary, results = prepro_data(
        str(PRE_DIR), df_all, dim_label, weights=STEP1_WEIGHTS
    )

    # 1.3 Split-half reliability
    reliability_summary, _ = compute_split_half_reliability(
        str(PRE_DIR), results, dim_label, n_splits=N_SPLITS, random_state=RANDOM_STATE
    )
    reliability_summary.to_csv(
        PRE_DIR / f"2_split_half_reliability_{dim_label}.csv", index=False
    )

    # 1.4 Correlation with SPoSE (printed only)
    correlate_real_dim(str(PRE_DIR), word_summary, dim_nr)
    # correlate_gpt_dim(str(PRE_DIR), word_summary, dim_nr)


# --------------------------------------------------------------------------- #
# 2. Post-exclusion
# --------------------------------------------------------------------------- #
def find_preprocessed_dims(directory):
    """All dimension labels (e.g. "d30", "d46_round2") with a 1a pre-exclusion file,
    sorted by dimension number and round."""
    dims = []
    for path in directory.glob("1a_ratings_*_preexclusion.csv"):
        match = PRE_NAME_PATTERN.match(path.name)
        if match is None:
            print(f"Skipping {path.name}: not a dimension file")
            continue
        dim_label, dim_number, round_nr = match.groups()
        dims.append((int(dim_number), int(round_nr or 1), dim_label))
    return [dim_label for *_, dim_label in sorted(dims)]


def analyse_post_exclusion(dim_label):
    """Exclude deviating HITs for one dimension and recompute all statistics.
    Returns the IDs of the excluded participants."""
    print(f"\n===== Post-exclusion: {dim_label} =====")

    df = pd.read_csv(PRE_DIR / f"1a_ratings_{dim_label}_preexclusion.csv")
    dimension_name = df["Dimension"].iloc[0]

    # 2.1 Flag and exclude participants
    # plot_rt_distributions(df)  # RT is not a good criterion
    df = flag_fast_hits(df, step1_cutoff=2000, step2_cutoff=800, x=5)
    df, _ = compute_hit_deviation_scores(df)
    df, cheater_ids = flag_hit_deviation_scores(
        df, cut_off=2, cut_off_score="overall_deviation"
    )

    df_clean = df[~df["deviated_from_median"]]
    print(f"N trials pre / post exclusion: {len(df)} / {len(df_clean)}")
    df_clean.to_csv(POST_DIR / f"3a_ratings_{dim_label}_postexclusion.csv", index=False)

    # 2.2 Word averages
    word_summary = aggregate_across_words(df_clean, columns=AGGREGATE_COLUMNS)
    word_summary["Dimension"] = dimension_name
    word_summary.to_csv(
        POST_DIR / f"3b_ratings_{dim_label}_postexclusion_average.csv", index=False
    )

    # 2.3 Split-half reliability
    reliability_summary, _ = compute_split_half_reliability(
        str(POST_DIR), df_clean, dim_label, n_splits=N_SPLITS, random_state=RANDOM_STATE
    )
    reliability_summary.to_csv(
        POST_DIR / f"4_split_half_reliability_{dim_label}.csv", index=False
    )

    # 2.4 Correlations with SPoSE and GPT ratings
    corr_spose = correlate_real_dim(str(POST_DIR), word_summary, dim_label)
    corr_gpt = correlate_gpt_dim(str(POST_DIR), word_summary, dim_label)
    corr_spose.to_csv(
        POST_DIR / f"correlations_connect_spose_{dim_label}.csv", index=False
    )
    corr_gpt.to_csv(
        POST_DIR / f"correlations_connect_GPT-raings_{dim_label}.csv", index=False
    )

    return cheater_ids


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    for raw_path in sorted(RAW_DIR.glob("*.csv")):
        analyse_pre_exclusion(raw_path)

    dim_labels = find_preprocessed_dims(PRE_DIR)
    print(f"\nFound {len(dim_labels)} preprocessed dimensions: {dim_labels}")

    cheater_ids = [analyse_post_exclusion(dim_label) for dim_label in dim_labels]

    # Universal block list across all processed dimensions
    cheater_df = pd.DataFrame(
        {"participantId": [pid for ids in cheater_ids for pid in ids]}
    )
    cheater_df.to_csv(CHEATER_LIST_PATH, index=False)
    print(f"\nSaved {len(cheater_df)} excluded participant IDs to {CHEATER_LIST_PATH}")


if __name__ == "__main__":
    main()
