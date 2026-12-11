# helper functions to analyse the Connect dim_label study 
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import pandas as pd
import json
from os.path import join as pjoin
from scipy.stats import pearsonr, spearmanr


###############################################################################################################
#
# Prepr Data (Pre-Exclusion)
#
###############################################################################################################
import json
import pandas as pd
from os.path import join as pjoin
from scipy.stats import spearmanr

def parseDatasetInfo(filePath):
    """
    Extract the SPoSE dimension and data-collection round from a ratings
    or reliability filename.

    Examples
    --------
    3b_ratings_d11_postexclusion_average.csv
        -> baseDimension='d11', dataset='d11', roundNumber=1

    3b_ratings_d11_round2_postexclusion_average.csv
        -> baseDimension='d11', dataset='d11_round2', roundNumber=2

    4_split_half_reliability_11.csv
        -> baseDimension='d11', dataset='d11', roundNumber=1

    4_split_half_reliability_d11_round.csv
        -> baseDimension='d11', dataset='d11_round2', roundNumber=2
    """
    fileName = Path(filePath).stem.lower()

    # First try filenames containing dXX
    dimensionMatch = re.search(r"_d(\d+)(?:_|$)", fileName)

    # Older reliability files use reliability_11 rather than reliability_d11
    if dimensionMatch is None:
        dimensionMatch = re.search(r"reliability_(\d+)(?:_|$)", fileName)

    if dimensionMatch is None:
        raise ValueError(f"Could not extract dimension from filename: {fileName}")

    dimensionNumber = int(dimensionMatch.group(1))
    baseDimension = f"d{dimensionNumber}"

    # Your reliability files call round 2 simply "_round"
    roundMatch = re.search(r"(?:^|_)(round\d*|round)(?:_|$)", fileName)

    if roundMatch is None:
        roundNumber = 1
    else:
        roundLabel = roundMatch.group(1)

        if roundLabel == "round":
            roundNumber = 2
        else:
            roundNumber = int(roundLabel.replace("round", ""))

    if roundNumber == 1:
        dataset = baseDimension
    else:
        dataset = f"{baseDimension}_round{roundNumber}"

    return {
        "baseDimension": baseDimension,
        "dimensionNumber": dimensionNumber,
        "roundNumber": roundNumber,
        "dataset": dataset,
    }
    
    
def correlate_step1_step2(results, dim_nr=None):
    """Correlate weighted step-1 scores with step-2 ratings when step 1 exists."""

    required_columns = {"step1_weighted_score", "step2_rating"}
    if not required_columns.issubset(results.columns):
        print("Step 1 not present; skipping step1-step2 correlation.")
        return None, None

    rho, p_value = spearmanr(
        pd.to_numeric(results["step1_weighted_score"], errors="coerce"),
        pd.to_numeric(results["step2_rating"], errors="coerce"),
        nan_policy="omit",
    )

    if dim_nr is not None:
        print(f"#############{dim_nr}#######################")

    print("correlation step1 and step2--------------")
    print(f"Spearman rho: {rho:.3f}")
    print(f"p-value: {p_value:.4g}")

    return rho, p_value

def compute_weighted_score(first_rating_list, weights):
    """Compute the weighted score for one step-1 rating."""

    return sum(
        weight * int(score)
        for weight, score in zip(weights, first_rating_list)
    )


def preprocess_ratings(df_all, weights=[1.2, 1.0, 0.8, 0.6]):
    """Convert the raw HIT dataframe into one row per rated word.

    Step 1 is optional. If the raw task JSON does not contain the
    ``first_step`` variable, only step 2 is processed.
    """

    # Drop returned HITs
    df = df_all.dropna(subset=["SubmittedData_taskData"]).copy()
    data = df["SubmittedData_taskData"].apply(
        lambda value: json.loads(value) if isinstance(value, str) else value
    )

    # A file is treated as a step-1 dataset only if every submitted HIT
    # contains a non-empty first_step variable. This prevents mixed output
    # when one or more HITs were collected with the step-2-only version.
    has_step1 = len(data) > 0 and data.apply(
        lambda trial: (
            isinstance(trial, dict)
            and "first_step" in trial
            and pd.notna(trial["first_step"])
            and str(trial["first_step"]).strip() != ""
        )
    ).all()

    has_step1_rt = has_step1 and data.apply(
        lambda trial: (
            "first_step_RT" in trial
            and pd.notna(trial["first_step_RT"])
            and str(trial["first_step_RT"]).strip() != ""
        )
    ).all()

    if has_step1:
        print("Step 1 detected: processing step 1 and step 2.")
    else:
        print("Step 1 not detected: processing step 2 only.")

    rows = []

    for i, trial in enumerate(data):
        property_name = df["TaskData_Property"].iloc[i]
        pid = df["ParticipantId"].iloc[i]
        gender = df["Gender"].iloc[i]
        sex = df["Sex"].iloc[i]
        age = df["Age"].iloc[i]

        objects = trial["getWord"].split(", ")
        step2_rt = trial["RT"].split(", ")
        step2 = trial["step_2"].split(", ")

        if has_step1:
            step1 = trial["first_step"].split(" | ")
            step1_rt = trial["first_step_RT"].split(", ") if has_step1_rt else None

        for j, obj in enumerate(objects):
            row = {
                "Dimension": property_name,
                "Hit_nr": i,
                "ParticipantId": pid,
                "Age": age,
                "Sex": sex,
                "Gender": gender,
                "Word": obj,
                "step2_rating": step2[j],
                "step2_RT": step2_rt[j],
            }

            if has_step1:
                first_rating_list = step1[j].split(", ")

                try:
                    first_rating_score = compute_weighted_score(
                        first_rating_list,
                        weights,
                    )
                except ValueError:
                    print("Invalid rating:")
                    print("participantId:", pid)
                    print("Object:", obj)
                    print("Raw step-1 value:", repr(step1[j]))
                    print("Parsed ratings:", first_rating_list)
                    raise

                row["step1_rating"] = first_rating_list
                row["step1_weighted_score"] = first_rating_score

                if has_step1_rt:
                    row["step1_RT"] = step1_rt[j]

            rows.append(row)

    return pd.DataFrame(rows)

def aggregate_across_words(
    results,
    columns=None,
    word_column="Word",
):
    """
    Aggregate repeated observations across words.

    Can be applied to any preprocessed dataframe containing one row
    per observation and a Word column.
    """

    if columns is None:
        columns = [
            "step1_weighted_score",
            "step1_RT",
            "step2_rating",
            "step2_RT",
        ]

    # Work on a copy so the input dataframe is not modified
    results = results.copy()

    # Only aggregate columns that are actually present
    columns = [
        column
        for column in columns
        if column in results.columns
    ]

    results[columns] = results[columns].apply(
        lambda x: pd.to_numeric(x, errors="coerce")
    )

    word_summary = (
        results
        .groupby(word_column)
        .agg(
            N_rating=(word_column, "size"),
            **{
                f"{column}_{stat}": (column, stat)
                for column in columns
                for stat in ["mean", "min", "max", "std"]
            },
        )
        .reset_index()
    )

    return word_summary


def prepro_data(
    outdir,
    df_all,
    dim_nr,
    weights=[1.2, 1.0, 0.8, 0.6],
):
    """Run the complete preprocessing and aggregation pipeline."""

    results = preprocess_ratings(
        df_all,
        weights=weights,
    )

    results.to_csv(
        pjoin(
            outdir,
            f"1a_ratings_{dim_nr}_preexclusion.csv",
        ),
        index=False,
    )

    if "step1_weighted_score" in results.columns:
        correlate_step1_step2(
            results,
            dim_nr=dim_nr,
        )

    word_summary = aggregate_across_words(results)
    word_summary["Dimension"] = results["Dimension"].iloc[0]

    word_summary.to_csv(
        pjoin(
            outdir,
            f"1b_ratings_{dim_nr}_preexclusion_average.csv",
        ),
        index=False,
    )

    return word_summary, results

import ast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def compute_split_half_reliability(
    outpath,
    results,
    dim_nr, 
    n_splits=1000,
    random_state=42,
     
):
    """
    Compute split-half reliability across repeated ratings of each word.

    Reliability is computed for all rating columns that are available.
    Step-1 measures are skipped automatically when step 1 was not collected.

    Saved A summary CSV containing the mean and standard deviation of the
           reliability estimates.
        

    Parameters
    ----------
    outpath: where the resutls are saved
    
    results : pandas.DataFrame
        DataFrame returned by prepro_data().

    n_splits : int
        Number of random split-half iterations.

    random_state : int
        Random seed for reproducibility.


    Returns
    -------
    reliability_summary : pandas.DataFrame
        Summary of the reliability estimates.

    reliability_distributions : dict
        Dictionary containing all split-half reliability estimates.
    """

    data = results.copy()

    # ------------------------------------------------------------
    # Parse individual step-1 ratings
    # ------------------------------------------------------------

    def parse_step1_rating(rating):

        if isinstance(rating, str):

            try:
                parsed_rating = ast.literal_eval(rating)

                if isinstance(
                    parsed_rating,
                    (list, tuple, np.ndarray),
                ):
                    rating = list(parsed_rating)

                else:
                    rating = [parsed_rating]

            except (ValueError, SyntaxError):

                rating = [
                    value.strip()
                    for value in rating.split(",")
                ]

        elif isinstance(
            rating,
            (list, tuple, np.ndarray),
        ):

            rating = list(rating)

        elif pd.isna(rating):

            rating = []

        else:

            rating = [rating]

        return rating

    columns = {}

    if "step1_rating" in data.columns:
        parsed_step1_ratings = data["step1_rating"].apply(parse_step1_rating)

        # ------------------------------------------------------------
        # Create separate columns for the three step-1 subratings
        # ------------------------------------------------------------

        for rating_index in range(3):
            column_name = f"step1_rating_{rating_index + 1}"
            data[column_name] = parsed_step1_ratings.apply(
                lambda ratings: ratings[rating_index]
                if len(ratings) > rating_index
                else np.nan
            )
            data[column_name] = pd.to_numeric(data[column_name], errors="coerce")
            columns[column_name] = column_name

    if "step1_weighted_score" in data.columns:
        data["step1_weighted_score"] = pd.to_numeric(
            data["step1_weighted_score"], errors="coerce"
        )
        columns["step1_weighted_score"] = "step1_weighted_score"

    if "step2_rating" in data.columns:
        data["step2_rating"] = pd.to_numeric(data["step2_rating"], errors="coerce")
        columns["step2_rating"] = "step2_rating"

    if not columns:
        raise ValueError("No step-1 or step-2 rating columns were found.")

    random_generator = np.random.default_rng(
        random_state
    )

    reliability_distributions = {}

    # ------------------------------------------------------------
    # Compute reliability for each rating separately
    # ------------------------------------------------------------

    for rating_name, column in columns.items():

        split_results = []

        for split_nr in range(n_splits):

            half1_rows = []
            half2_rows = []

            for word, word_data in data.groupby("Word"):

                word_data = (
                    word_data[
                        ["Word", column]
                    ]
                    .dropna()
                    .reset_index(drop=True)
                )

                n_observations = len(word_data)

                if n_observations < 2:
                    continue

                indices = random_generator.permutation(
                    n_observations
                )

                split_point = (
                    n_observations // 2
                )

                half1_indices = (
                    indices[:split_point]
                )

                half2_indices = (
                    indices[split_point:]
                )

                half1_rating = (
                    word_data
                    .iloc[half1_indices][column]
                    .mean()
                )

                half2_rating = (
                    word_data
                    .iloc[half2_indices][column]
                    .mean()
                )

                half1_rows.append(
                    {
                        "Word": word,
                        "rating": half1_rating,
                    }
                )

                half2_rows.append(
                    {
                        "Word": word,
                        "rating": half2_rating,
                    }
                )

            half1 = pd.DataFrame(
                half1_rows
            )

            half2 = pd.DataFrame(
                half2_rows
            )

            if half1.empty or half2.empty:
                continue

            matched = (
                half1.merge(
                    half2,
                    on="Word",
                    suffixes=(
                        "_half1",
                        "_half2",
                    ),
                )
                .dropna()
            )

            if len(matched) < 3:
                continue

            half1_values = matched[
                "rating_half1"
            ]

            half2_values = matched[
                "rating_half2"
            ]

            if (
                half1_values.nunique() < 2
                or half2_values.nunique() < 2
            ):
                continue

            pearson_r, _ = pearsonr(
                half1_values,
                half2_values,
            )

            spearman_r, _ = spearmanr(
                half1_values,
                half2_values,
            )

            pearson_sb = (
                2 * pearson_r
                / (1 + pearson_r)
                if np.isfinite(pearson_r)
                and pearson_r > -1
                else np.nan
            )

            spearman_sb = (
                2 * spearman_r
                / (1 + spearman_r)
                if np.isfinite(spearman_r)
                and spearman_r > -1
                else np.nan
            )

            split_results.append(
                {
                    "split_nr": split_nr + 1,
                    "pearson_r": pearson_r,
                    "pearson_sb": pearson_sb,
                    "spearman_r": spearman_r,
                    "spearman_sb": spearman_sb,
                    "n_words": len(matched),
                }
            )

        reliability_distributions[
            rating_name
        ] = pd.DataFrame(
            split_results
        )

    # ------------------------------------------------------------
    # Create summary table
    # ------------------------------------------------------------

    summary_rows = []

    for (
        rating_name,
        split_results,
    ) in reliability_distributions.items():

        if split_results.empty:

            summary_rows.append(
                {
                    "rating": rating_name,
                    "pearson_r_mean": np.nan,
                    "pearson_r_std": np.nan,
                    "pearson_sb_mean": np.nan,
                    "pearson_sb_std": np.nan,
                    "spearman_r_mean": np.nan,
                    "spearman_r_std": np.nan,
                    "spearman_sb_mean": np.nan,
                    "spearman_sb_std": np.nan,
                    "mean_n_words": np.nan,
                    "n_valid_splits": 0,
                }
            )

            continue

        summary_rows.append(
            {
                "rating": rating_name,

                "pearson_r_mean":
                    split_results[
                        "pearson_r"
                    ].mean(),

                "pearson_r_std":
                    split_results[
                        "pearson_r"
                    ].std(),

                "pearson_sb_mean":
                    split_results[
                        "pearson_sb"
                    ].mean(),

                "pearson_sb_std":
                    split_results[
                        "pearson_sb"
                    ].std(),

                "spearman_r_mean":
                    split_results[
                        "spearman_r"
                    ].mean(),

                "spearman_r_std":
                    split_results[
                        "spearman_r"
                    ].std(),

                "spearman_sb_mean":
                    split_results[
                        "spearman_sb"
                    ].mean(),

                "spearman_sb_std":
                    split_results[
                        "spearman_sb"
                    ].std(),

                "mean_n_words":
                    split_results[
                        "n_words"
                    ].mean(),

                "n_valid_splits":
                    len(split_results),
            }
        )

    reliability_summary = pd.DataFrame(
        summary_rows
    )

  

    # ------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------

    print("----------------------")
    print("\nSplit-half reliability")
    print("----------------------")

    for _, row in reliability_summary.iterrows():

        print(
            f"\n{row['rating']}"
        )

        if row["n_valid_splits"] == 0:

            print(
                "No valid split-half "
                "reliability estimates."
            )

            continue

        print(
            "Pearson: "
            f"{row['pearson_r_mean']:.3f} "
            f"(SD = "
            f"{row['pearson_r_std']:.3f})"
        )

        print(
            "Pearson Spearman-Brown corrected: "
            f"{row['pearson_sb_mean']:.3f} "
            f"(SD = "
            f"{row['pearson_sb_std']:.3f})"
        )

        print(
            "Spearman: "
            f"{row['spearman_r_mean']:.3f} "
            f"(SD = "
            f"{row['spearman_r_std']:.3f})"
        )

        print(
            "Spearman Spearman-Brown corrected: "
            f"{row['spearman_sb_mean']:.3f} "
            f"(SD = "
            f"{row['spearman_sb_std']:.3f})"
        )

        print(
            "Mean number of words: "
            f"{row['mean_n_words']:.1f}"
        )

        print(
            "Valid splits: "
            f"{int(row['n_valid_splits'])}"
        )



    return (
        reliability_summary,
        reliability_distributions,
    )

def correlate_real_dim(
    outdir,
    word_summary,
    dim_nr,
    
):
    from utils import labelled_weights_w21_path
    spose = pd.read_csv(labelled_weights_w21_path())

    common_words = (
        spose.loc[spose["word"].isin(word_summary["Word"]), "word"]
        .drop_duplicates()
        .tolist()
    )

    spose_matched = spose.set_index("word").loc[common_words].reset_index()
    word_summary_matched = word_summary.set_index("Word").loc[common_words].reset_index()

    assert (
        spose_matched["word"].to_numpy()
        == word_summary_matched["Word"].to_numpy()
    ).all()

    score_columns = [
        column
        for column in ["step1_weighted_score_mean", "step2_rating_mean"]
        if column in word_summary_matched.columns
    ]

    if not score_columns:
        raise ValueError("Neither step-1 nor step-2 mean ratings were found.")

    correlation_data = pd.DataFrame({
        dim_nr: spose_matched[dim_nr.split("_round", 1)[0]],
        **{column: word_summary_matched[column] for column in score_columns},
    }).dropna()

    results = []

    print("----------------------")
    print("\nCorrelation with SPoSE dimension")
    print("----------------------")

    for score_column in score_columns:
        print(f"{score_column}---------------------")

        pearson_r, pearson_p = pearsonr(
            correlation_data[dim_nr],
            correlation_data[score_column],
        )
        spearman_r, spearman_p = spearmanr(
            correlation_data[dim_nr],
            correlation_data[score_column],
        )

        print(f"Pearson r = {pearson_r:.3f}, p = {pearson_p:.3g}")
        print(f"Spearman rho = {spearman_r:.3f}, p = {spearman_p:.3g}")

        results.extend([
            {
                "dimension": dim_nr,
                "score": score_column,
                "correlation_type": "pearson",
                "correlation": pearson_r,
                "p_value": pearson_p,
                "n": len(correlation_data),
            },
            {
                "dimension": dim_nr,
                "score": score_column,
                "correlation_type": "spearman",
                "correlation": spearman_r,
                "p_value": spearman_p,
                "n": len(correlation_data),
            },
        ])

    results_df = pd.DataFrame(results)


    return results_df

def correlate_gpt_dim(outdir, word_summary, dim_nr):
    # GPT-5 ratings (averaged z-scored runs) of the original label of each dimension, columns ordered d1-d50
    from utils import gpt_original_label_scores
    gpt = gpt_original_label_scores()

    gpt_columns = gpt.keys()  # "concept", then the labels of d1-d50
    base_dim = dim_nr.split("_round", 1)[0]
    gpt_dim_idx = int(base_dim[1:])
    cur_gpt_dim = gpt_columns[gpt_dim_idx]

    common_words = (
        gpt.loc[gpt["concept"].isin(word_summary["Word"]), "concept"]
        .drop_duplicates()
        .tolist()
    )

    gpt_matched = gpt.set_index("concept").loc[common_words].reset_index()
    word_summary_matched = word_summary.set_index("Word").loc[common_words].reset_index()

    assert (
        gpt_matched["concept"].to_numpy()
        == word_summary_matched["Word"].to_numpy()
    ).all()

    score_columns = [
        column
        for column in ["step1_weighted_score_mean", "step2_rating_mean"]
        if column in word_summary_matched.columns
    ]

    if not score_columns:
        raise ValueError("Neither step-1 nor step-2 mean ratings were found.")

    correlation_data = pd.DataFrame({
        dim_nr: gpt_matched[cur_gpt_dim],
        **{column: word_summary_matched[column] for column in score_columns},
    }).dropna()

    results = []

    print("----------------------")
    print("\nCorrelation with GPT generated dimension: ", cur_gpt_dim, "----------------------")
    print("----------------------")

    for score_column in score_columns:
        print(f"{score_column}---------------------")

        pearson_r, pearson_p = pearsonr(
            correlation_data[dim_nr],
            correlation_data[score_column],
        )
        spearman_r, spearman_p = spearmanr(
            correlation_data[dim_nr],
            correlation_data[score_column],
        )

        print(f"Pearson r = {pearson_r:.3f}, p = {pearson_p:.3g}")
        print(f"Spearman rho = {spearman_r:.3f}, p = {spearman_p:.3g}")

        results.extend([
            {
                "dimension": dim_nr,
                "score": score_column,
                "correlation_type": "pearson",
                "correlation": pearson_r,
                "p_value": pearson_p,
                "n": len(correlation_data),
            },
            {
                "dimension": dim_nr,
                "score": score_column,
                "correlation_type": "spearman",
                "correlation": spearman_r,
                "p_value": spearman_p,
                "n": len(correlation_data),
            },
        ])

    results_df = pd.DataFrame(results)


    return results_df

###############################################################################################################
#
# Exclude Cheater
#
###############################################################################################################
import ast
import numpy as np

import pandas as pd
import matplotlib.pyplot as plt

def plot_rt_distributions(df, bins=100, minRt=200, maxRt=7000):
    """Plot available reaction-time distributions for step 1 and/or step 2."""

    rt_columns = [column for column in ["step1_RT", "step2_RT"] if column in df.columns]

    if not rt_columns:
        raise ValueError("No step-1 or step-2 RT columns were found.")

    for rtCol in rt_columns:
        rtValues = pd.to_numeric(df[rtCol], errors="coerce").dropna()
        rtValues = rtValues[(rtValues >= minRt) & (rtValues <= maxRt)]

        medianRt = rtValues.median()
        print(f"{rtCol} median RT: {medianRt:.2f} ms")

        plt.figure(figsize=(8, 5))
        plt.hist(rtValues, bins=bins, range=(minRt, maxRt))
        plt.xlim(minRt, maxRt)
        plt.xlabel("Reaction time (ms)")
        plt.ylabel("Number of trials")
        plt.title(f"Distribution of {rtCol}")
        plt.tight_layout()
        plt.show()


def flag_fast_hits(
    df,
    step1_cutoff=None,
    step2_cutoff=None,
    x=3,
):
    """Flag HITs with too many fast responses using whichever RT steps exist."""

    df = df.copy()
    fast_flags = []

    if "step1_RT" in df.columns:
        if step1_cutoff is None:
            raise ValueError("step1_cutoff is required when step1_RT exists.")
        step1_rt = pd.to_numeric(df["step1_RT"], errors="coerce")
        step1_fast_count = (
            (step1_rt < step1_cutoff)
            .groupby(df["Hit_nr"])
            .transform("sum")
        )
        fast_flags.append(step1_fast_count >= x)

    if "step2_RT" in df.columns:
        if step2_cutoff is None:
            raise ValueError("step2_cutoff is required when step2_RT exists.")
        step2_rt = pd.to_numeric(df["step2_RT"], errors="coerce")
        step2_fast_count = (
            (step2_rt < step2_cutoff)
            .groupby(df["Hit_nr"])
            .transform("sum")
        )
        fast_flags.append(step2_fast_count >= x)

    if not fast_flags:
        raise ValueError("No step-1 or step-2 RT columns were found.")

    df["Threshold_exceeded"] = fast_flags[0]
    for flag in fast_flags[1:]:
        df["Threshold_exceeded"] = df["Threshold_exceeded"] | flag

    return df


def compute_hit_deviation_scores(
    df,
    hit_col="Hit_nr",
    participant_col="ParticipantId",
    word_col="Word",
    step1_col="step1_rating",
    step2_col="step2_rating",
):
    """Compute HIT deviation scores from the rating steps that are present."""

    df = df.copy()
    has_step1 = step1_col in df.columns
    has_step2 = step2_col in df.columns

    if not has_step1 and not has_step2:
        raise ValueError("Neither step-1 nor step-2 ratings were found.")

    def parse_rating_list(value):
        if isinstance(value, (list, tuple, np.ndarray)):
            ratings = value
        elif pd.isna(value):
            return []
        elif isinstance(value, str):
            try:
                parsed_value = ast.literal_eval(value)
                ratings = parsed_value if isinstance(parsed_value, (list, tuple)) else [parsed_value]
            except (ValueError, SyntaxError):
                ratings = [value]
        else:
            ratings = [value]

        numeric_ratings = []
        for rating in ratings:
            try:
                numeric_ratings.append(float(rating))
            except (ValueError, TypeError):
                continue
        return numeric_ratings

    def add_reference_median(data, value_col):
        reference_medians = (
            data.groupby(word_col)[value_col].median().rename("reference_median")
        )
        data = data.join(reference_medians, on=word_col)
        data["absolute_deviation"] = (
            data[value_col] - data["reference_median"]
        ).abs()
        return data

    score_tables = []

    if has_step1:
        step1_data = df[[hit_col, participant_col, word_col, step1_col]].copy()
        step1_data["step1_value"] = step1_data[step1_col].apply(parse_rating_list)
        step1_data = step1_data.explode("step1_value", ignore_index=True)
        step1_data["step1_value"] = pd.to_numeric(
            step1_data["step1_value"], errors="coerce"
        )
        step1_data = step1_data.dropna(subset=["step1_value"])
        step1_data = add_reference_median(step1_data, value_col="step1_value")
        step1_scores = (
            step1_data.groupby(hit_col)
            .agg(
                step1_mean_absolute_deviation=("absolute_deviation", "mean"),
                step1_n_ratings=("absolute_deviation", "count"),
            )
            .reset_index()
        )
        score_tables.append(step1_scores)

    if has_step2:
        step2_data = df[[hit_col, participant_col, word_col, step2_col]].copy()
        step2_data["step2_value"] = pd.to_numeric(step2_data[step2_col], errors="coerce")
        step2_data = step2_data.dropna(subset=["step2_value"])
        step2_data = add_reference_median(step2_data, value_col="step2_value")
        step2_scores = (
            step2_data.groupby(hit_col)
            .agg(
                step2_mean_absolute_deviation=("absolute_deviation", "mean"),
                step2_n_ratings=("absolute_deviation", "count"),
            )
            .reset_index()
        )
        score_tables.append(step2_scores)

    hit_scores = score_tables[0]
    for score_table in score_tables[1:]:
        hit_scores = hit_scores.merge(score_table, on=hit_col, how="outer")

    def standardize(series):
        std = series.std(ddof=0)
        if pd.isna(std) or std == 0:
            return pd.Series(0.0, index=series.index)
        return (series - series.mean()) / std

    deviation_columns = []

    if has_step1:
        hit_scores["step1_deviation_z"] = standardize(
            hit_scores["step1_mean_absolute_deviation"]
        )
        deviation_columns.append("step1_deviation_z")

    if has_step2:
        hit_scores["step2_deviation_z"] = standardize(
            hit_scores["step2_mean_absolute_deviation"]
        )
        deviation_columns.append("step2_deviation_z")

    hit_scores["overall_deviation"] = hit_scores[deviation_columns].mean(axis=1)
    hit_scores = hit_scores.sort_values(
        "overall_deviation", ascending=False
    ).reset_index(drop=True)

    df_scored = df.merge(hit_scores, on=hit_col, how="left")
    return df_scored, hit_scores


def flag_hit_deviation_scores(
    df_orig,
    cut_off,
    cut_off_score="overall_deviation",
):
    df = df_orig.copy()

    if cut_off_score not in df.columns:
        raise ValueError(
            f"Column '{cut_off_score}' not found in dataframe."
        )

    df["deviated_from_median"] = (
        df[cut_off_score] >= cut_off
    )

    cheater_id = df.loc[
        df["deviated_from_median"],
        "ParticipantId",
    ].unique()

    return df, cheater_id



####################### PLOT RESULTS ########################
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr


def correlateDimensionsWithSpose(
    filePaths,
    reliabilityPaths,
    gptPath=None,  # default: GPT-5 ratings of the original labels (utils.gpt_original_label_scores)
    sposePath=None,  # default: labelled_weights_w21_path() from utils
    scoreColumn="step2_rating_mean",
    step1ScoreColumn="step1_weighted_score_mean",
    csvWordColumn="Word",
    sposeWordColumn="word",
    gptWordColumn=None,
    reliabilityRating=None,
    reliabilityColumn="pearson_sb_mean",
    plotGptRatings=True,
    plotStep1Weighted=True,
    outputCsv=None,
    outputPlot=None,
):
    """
    Correlate human validation ratings and GPT-derived scores with
    corresponding SPoSE dimensions and plot split-half reliability.

    Supports multiple human-validation datasets for the same SPoSE
    dimension, for example:

        d11
        d11_round2

    Both datasets are correlated with SPoSE dimension d11, but are
    retained as separate rows and separate points/bars in the plot.

    Parameters
    ----------
    filePaths : list
        Paths to human validation rating files.

    reliabilityPaths : list
        Paths to split-half reliability files.

    scoreColumn : str
        Main human-rating column to correlate with SPoSE and show as bars.

    step1ScoreColumn : str or None
        Column containing weighted Step 1 scores. These correlations are
        calculated in addition to the main scoreColumn when available.

    plotGptRatings : bool
        If True, plot GPT-SPoSE correlations.

    plotStep1Weighted : bool
        If True, plot weighted Step 1-SPoSE correlations.
        The correlations are still calculated and returned when False.

    outputCsv : str or None
        Optional path for saving the combined results table.

    outputPlot : str or None
        Optional path for saving the figure.

    Expected filename examples
    --------------------------
    Ratings:
        3b_ratings_d11_postexclusion_average.csv
        3b_ratings_d11_round2_postexclusion_average.csv

    Reliability:
        4_split_half_reliability_11.csv
        4_split_half_reliability_d11.csv
        4_split_half_reliability_d11_round.csv
        4_split_half_reliability_d11_round2.csv

    Notes
    -----
    A reliability filename ending in "_round" is interpreted as round 2.
    """

    import re
    from pathlib import Path

    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.stats import pearsonr

    # ------------------------------------------------------------------
    # Helper: identify SPoSE dimension and data-collection round
    # ------------------------------------------------------------------

    def parseDatasetInfo(filePath):
        fileName = Path(filePath).stem.lower()

        # Standard filenames containing dXX
        dimensionMatch = re.search(r"(?:^|_)d(\d+)(?:_|$)", fileName)

        # Some old reliability files are called reliability_11.csv
        # rather than reliability_d11.csv
        if dimensionMatch is None:
            dimensionMatch = re.search(r"reliability_(\d+)(?:_|$)", fileName)

        if dimensionMatch is None:
            raise ValueError(f"Could not extract a dimension number from filename: {fileName}")

        dimensionNumber = int(dimensionMatch.group(1))
        baseDimension = f"d{dimensionNumber}"

        # Detect round2, round3, etc.
        roundMatch = re.search(r"(?:^|_)round(\d*)(?:_|$)", fileName)

        if roundMatch is None:
            roundNumber = 1
        else:
            roundText = roundMatch.group(1)

            # "_round" without a number means round 2
            if roundText == "":
                roundNumber = 2
            else:
                roundNumber = int(roundText)

        if roundNumber == 1:
            dataset = baseDimension
        else:
            dataset = f"{baseDimension}_round{roundNumber}"

        return {
            "dataset": dataset,
            "baseDimension": baseDimension,
            "dimensionNumber": dimensionNumber,
            "roundNumber": roundNumber,
        }

    # ------------------------------------------------------------------
    # Load SPoSE and GPT data
    # ------------------------------------------------------------------

    if sposePath is None:
        from utils import labelled_weights_w21_path
        sposePath = labelled_weights_w21_path()
    sposeDf = pd.read_csv(sposePath)
    if gptPath is None:
        from utils import gpt_original_label_scores
        gptDf = gpt_original_label_scores()
    else:
        gptDf = pd.read_csv(gptPath)

    if gptWordColumn is None:
        gptWordColumn = gptDf.columns[0]

    if sposeWordColumn not in sposeDf.columns:
        raise ValueError(f"SPoSE word column '{sposeWordColumn}' was not found.")

    if gptWordColumn not in gptDf.columns:
        raise ValueError(f"GPT word column '{gptWordColumn}' was not found.")

    # ------------------------------------------------------------------
    # Determine which reliability measure corresponds to scoreColumn
    # ------------------------------------------------------------------

    reliabilityRatingMap = {
        "step2_rating_mean": "step2_rating",
        "step1_weighted_score_mean": "step1_weighted_score",
    }

    if reliabilityRating is None:
        if scoreColumn not in reliabilityRatingMap:
            raise ValueError(
                f"No reliability rating is defined for scoreColumn='{scoreColumn}'. "
                f"Valid options are: {list(reliabilityRatingMap)}"
            )

        reliabilityRating = reliabilityRatingMap[scoreColumn]

    # Human-readable plot label
    scoreLabelMap = {
        "step2_rating_mean": "Step 2 ratings",
        "step1_weighted_score_mean": "Weighted step 1 ratings",
    }

    scoreLabel = scoreLabelMap.get(scoreColumn, scoreColumn)

    # ------------------------------------------------------------------
    # Pair GPT columns with SPoSE dimensions
    # ------------------------------------------------------------------

    gptColumns = list(gptDf.columns[1:])
    sposeDimensionColumns = list(sposeDf.columns[2:])

    if len(gptColumns) != len(sposeDimensionColumns):
        raise ValueError(
            "The number of GPT score columns does not match the number of "
            f"SPoSE dimension columns: {len(gptColumns)} GPT columns versus "
            f"{len(sposeDimensionColumns)} SPoSE columns."
        )

    dimensionPairs = list(zip(sposeDimensionColumns, gptColumns))
    gptColumnByDimension = dict(dimensionPairs)

    # ------------------------------------------------------------------
    # Align GPT and SPoSE words
    # ------------------------------------------------------------------

    gptSubset = (
        gptDf[[gptWordColumn] + gptColumns]
        .groupby(gptWordColumn, as_index=False)
        .mean(numeric_only=True)
    )

    sposeSubsetForGpt = (
        sposeDf[[sposeWordColumn] + sposeDimensionColumns]
        .drop_duplicates(subset=sposeWordColumn)
        .copy()
    )

    matchedGptDf = sposeSubsetForGpt.merge(
        gptSubset,
        left_on=sposeWordColumn,
        right_on=gptWordColumn,
        how="inner",
        validate="one_to_one",
    )

    # ------------------------------------------------------------------
    # GPT-SPoSE correlations
    # ------------------------------------------------------------------

    gptResults = []

    for sposeDimension, gptColumn in dimensionPairs:
        correlationDf = matchedGptDf[[sposeDimension, gptColumn]].dropna()

        if len(correlationDf) < 2:
            raise ValueError(
                f"Not enough matched words for GPT column '{gptColumn}' "
                f"and SPoSE dimension '{sposeDimension}'."
            )

        if correlationDf[sposeDimension].nunique() < 2:
            raise ValueError(f"The SPoSE values for '{sposeDimension}' are constant.")

        if correlationDf[gptColumn].nunique() < 2:
            raise ValueError(f"The GPT values in '{gptColumn}' are constant.")

        gptCorrelation, gptPValue = pearsonr(
            correlationDf[sposeDimension],
            correlationDf[gptColumn],
        )

        gptResults.append({
            "baseDimension": sposeDimension,
            "gptColumn": gptColumn,
            "gptCorrelation": gptCorrelation,
            "gptPValue": gptPValue,
            "gptN": len(correlationDf),
        })

    gptResultsDf = pd.DataFrame(gptResults)

    # ------------------------------------------------------------------
    # Human rating-SPoSE correlations
    # ------------------------------------------------------------------

    humanResults = []

    for filePath in filePaths:
        fileName = Path(filePath).name
        datasetInfo = parseDatasetInfo(filePath)

        dataset = datasetInfo["dataset"]
        baseDimension = datasetInfo["baseDimension"]
        dimensionNumber = datasetInfo["dimensionNumber"]
        roundNumber = datasetInfo["roundNumber"]

        if baseDimension not in sposeDf.columns:
            raise ValueError(
                f"SPoSE dimension '{baseDimension}' required for "
                f"'{dataset}' was not found."
            )

        ratingsDf = pd.read_csv(filePath)

        requiredColumns = {csvWordColumn, scoreColumn}
        missingColumns = requiredColumns - set(ratingsDf.columns)

        if missingColumns:
            raise ValueError(
                f"{fileName} is missing the following columns: "
                f"{sorted(missingColumns)}"
            )

        sposeSubset = (
            sposeDf[[sposeWordColumn, baseDimension]]
            .drop_duplicates(subset=sposeWordColumn)
            .copy()
        )

        def computeHumanCorrelation(ratingColumn):
            ratingsSubset = ratingsDf[[csvWordColumn, ratingColumn]].copy()

            ratingsSubset[ratingColumn] = pd.to_numeric(
                ratingsSubset[ratingColumn],
                errors="coerce",
            )

            ratingsSubset = (
                ratingsSubset
                .groupby(csvWordColumn, as_index=False)[ratingColumn]
                .mean()
            )

            matchedDf = sposeSubset.merge(
                ratingsSubset,
                left_on=sposeWordColumn,
                right_on=csvWordColumn,
                how="inner",
                validate="one_to_one",
            )

            correlationDf = matchedDf[[baseDimension, ratingColumn]].dropna()

            if len(correlationDf) < 2:
                raise ValueError(
                    f"Not enough valid matched words for {dataset} and "
                    f"'{ratingColumn}'. Found {len(correlationDf)}."
                )

            if correlationDf[baseDimension].nunique() < 2:
                raise ValueError(f"The SPoSE values for {baseDimension} are constant.")

            if correlationDf[ratingColumn].nunique() < 2:
                raise ValueError(
                    f"The values in '{ratingColumn}' are constant "
                    f"for {dataset}."
                )

            correlation, pValue = pearsonr(
                correlationDf[baseDimension],
                correlationDf[ratingColumn],
            )

            return correlation, pValue, len(correlationDf)

        # Main rating type selected through scoreColumn
        correlation, pValue, nWords = computeHumanCorrelation(scoreColumn)

        # Optional second correlation for weighted Step 1.
        # Do not calculate it again when scoreColumn itself is already
        # step1_weighted_score_mean.
        hasStep1 = (
            step1ScoreColumn is not None
            and step1ScoreColumn != scoreColumn
            and step1ScoreColumn in ratingsDf.columns
        )

        if hasStep1:
            step1Correlation, step1PValue, step1N = computeHumanCorrelation(step1ScoreColumn)
        else:
            step1Correlation = float("nan")
            step1PValue = float("nan")
            step1N = 0

        humanResults.append({
            "dataset": dataset,
            "baseDimension": baseDimension,
            "dimensionNumber": dimensionNumber,
            "roundNumber": roundNumber,
            "correlation": correlation,
            "pValue": pValue,
            "n": nWords,
            "step1Correlation": step1Correlation,
            "step1PValue": step1PValue,
            "step1N": step1N,
            "hasStep1": hasStep1,
            "filePath": str(filePath),
        })

    humanResultsDf = pd.DataFrame(humanResults)

    # Catch accidental duplicate ratings files
    if humanResultsDf["dataset"].duplicated().any():
        duplicateDatasets = (
            humanResultsDf.loc[
                humanResultsDf["dataset"].duplicated(keep=False),
                "dataset",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Multiple human-rating files were found for: "
            f"{duplicateDatasets}"
        )

    # ------------------------------------------------------------------
    # Split-half reliability
    # ------------------------------------------------------------------

    reliabilityResults = []

    for reliabilityPath in reliabilityPaths:
        reliabilityFileName = Path(reliabilityPath).name
        reliabilityDf = pd.read_csv(reliabilityPath)

        datasetInfo = parseDatasetInfo(reliabilityPath)

        dataset = datasetInfo["dataset"]
        baseDimension = datasetInfo["baseDimension"]
        roundNumber = datasetInfo["roundNumber"]

        requiredReliabilityColumns = {
            "rating",
            reliabilityColumn,
        }

        missingReliabilityColumns = requiredReliabilityColumns - set(reliabilityDf.columns)

        if missingReliabilityColumns:
            raise ValueError(
                f"{reliabilityFileName} is missing the following columns: "
                f"{sorted(missingReliabilityColumns)}"
            )

        reliabilityRow = reliabilityDf.loc[
            reliabilityDf["rating"] == reliabilityRating
        ]

        if len(reliabilityRow) != 1:
            raise ValueError(
                f"Expected exactly one '{reliabilityRating}' row for "
                f"{dataset}, but found {len(reliabilityRow)}."
            )

        reliabilityValue = reliabilityRow.iloc[0][reliabilityColumn]

        reliabilityResults.append({
            "dataset": dataset,
            "baseDimension": baseDimension,
            "roundNumber": roundNumber,
            "splitHalfReliability": reliabilityValue,
            "reliabilityFilePath": str(reliabilityPath),
        })

    reliabilityResultsDf = pd.DataFrame(reliabilityResults)

    if reliabilityResultsDf["dataset"].duplicated().any():
        duplicateDatasets = (
            reliabilityResultsDf.loc[
                reliabilityResultsDf["dataset"].duplicated(keep=False),
                "dataset",
            ]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Multiple reliability files were found for: "
            f"{duplicateDatasets}"
        )

    # ------------------------------------------------------------------
    # Combine human, GPT, and reliability results
    # ------------------------------------------------------------------

    resultsDf = (
        humanResultsDf
        .merge(
            gptResultsDf,
            on="baseDimension",
            how="left",
            validate="many_to_one",
        )
        .merge(
            reliabilityResultsDf[
                [
                    "dataset",
                    "splitHalfReliability",
                    "reliabilityFilePath",
                ]
            ],
            on="dataset",
            how="left",
            validate="one_to_one",
        )
        .sort_values(["dimensionNumber", "roundNumber"])
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # Check that every human dataset has matching reliability
    # ------------------------------------------------------------------

    missingReliabilityDatasets = resultsDf.loc[
        resultsDf["splitHalfReliability"].isna(),
        "dataset",
    ].tolist()

    if missingReliabilityDatasets:
        raise ValueError(
            "No split-half reliability was found for: "
            f"{missingReliabilityDatasets}"
        )

    # ------------------------------------------------------------------
    # Axis labels
    # ------------------------------------------------------------------

    resultsDf["gptColumn"] = resultsDf["baseDimension"].map(gptColumnByDimension)

    resultsDf["axisLabel"] = (
        resultsDf["dataset"]
        + ": "
        + resultsDf["gptColumn"]
    )

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------

    for _, row in resultsDf.iterrows():
        print(
            f"{row['dataset']} -> SPoSE {row['baseDimension']} "
            f"({row['gptColumn']}): "
            f"{scoreLabel}-SPoSE r = {row['correlation']:.3f}, "
            f"GPT-SPoSE r = {row['gptCorrelation']:.3f}, "
            f"split-half reliability = "
            f"{row['splitHalfReliability']:.3f}"
        )

        if row["hasStep1"]:
            print(
                f"    Weighted step 1-SPoSE r = "
                f"{row['step1Correlation']:.3f}"
            )

    # ------------------------------------------------------------------
    # Save combined results
    # ------------------------------------------------------------------

    if outputCsv is not None:
        outputCsvPath = Path(outputCsv)
        outputCsvPath.parent.mkdir(parents=True, exist_ok=True)

        resultsDf.to_csv(outputCsvPath, index=False)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    figureWidth = max(8, len(resultsDf) * 0.65)

    fig, ax = plt.subplots(figsize=(figureWidth, 8))

    xPositions = list(range(len(resultsDf)))

    # Main selected human rating
    ax.bar(
        xPositions,
        resultsDf["correlation"],
        color="gray",
        label=f"{scoreLabel}-SPoSE",
        zorder=1,
    )

    # Optional weighted Step 1 line
    if plotStep1Weighted and resultsDf["step1Correlation"].notna().any():
        ax.plot(
            xPositions,
            resultsDf["step1Correlation"],
            color="blue",
            marker="o",
            linewidth=2,
            label="Weighted step 1 ratings-SPoSE",
            zorder=3,
        )

    # Split-half reliability of the selected human rating
    ax.plot(
        xPositions,
        resultsDf["splitHalfReliability"],
        color="black",
        marker="o",
        linewidth=2,
        label=f"Split-half reliability ({reliabilityRating})",
        zorder=4,
    )

    # GPT-SPoSE correlation
    if plotGptRatings:
        ax.plot(
            xPositions,
            resultsDf["gptCorrelation"],
            color="red",
            marker="o",
            linewidth=2,
            label="GPT-SPoSE",
            zorder=2,
        )

    ax.axhline(0, linewidth=1, color="black")

    ax.set_xticks(xPositions)

    ax.set_xticklabels(
        resultsDf["axisLabel"],
        rotation=45,
        ha="right",
    )

    ax.set_xlabel("SPoSE dimension / validation dataset")

    ax.set_ylabel("Correlation / reliability")

    ax.set_title(
        f"{scoreLabel} correlations with SPoSE dimensions "
        "and split-half reliability"
    )

    ax.set_ylim(-0.1, 1.0)

    ax.legend()
    fig.tight_layout()

    if outputPlot is not None:
        outputPlotPath = Path(outputPlot)
        outputPlotPath.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            outputPlotPath,
            dpi=300,
            bbox_inches="tight",
        )

    plt.show()

    return resultsDf