"""
Participant demographics of the dimension-label validation study, pre and post exclusion.

For every participant (pooled across all dimension files) the script reports
- the number of HITs and the number of word trials (mean, SD, min, max)
- age (mean, SD, min, max)
- sex and gender (counts and percentages)

Two modes:
- SELECTED_DIMS = None: use all result files; the summaries are written to the
  pre_exclusion and post_exclusion folders.
- SELECTED_DIMS = ["d3_round2", "d35", ...]: only use these dimensions; both
  summaries are written to SELECTED_OUTDIR. "dim3_round2" is accepted as well.

Only reads the existing result files (1a_*_preexclusion.csv / 3a_*_postexclusion.csv),
nothing is recomputed.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
RESULTS_DIR = (ROOT / "experiments/dim_label_validation/results")
PRE_DIR = RESULTS_DIR / "pre_exclusion"
POST_DIR = RESULTS_DIR / "post_exclusion"

SELECTED_DIMS = [
    "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10",
    "d11", "d12", "d13_round2", "d14", "d15", "d16", "d17", "d18", "d19", "d20",
    "d21", "d22", "d23", "d24", "d25", "d26", "d27", "d28", "d29", "d30_round3",
    "d31_round3", "d32", "d33", "d34", "d35", "d36", "d37_round2", "d38", "d39", "d40",
    "d41", "d42", "d43", "d44", "d45", "d46", "d47_round3", "d48_round2", "d49_round2", "d50",
]

SELECTED_DIMS = None  
SELECTED_OUTDIR = RESULTS_DIR / "demographics_only_final_dim_labels"

STAGES = {
    "pre_exclusion": (PRE_DIR, "1a_ratings_{}_preexclusion.csv"),
    "post_exclusion": (POST_DIR, "3a_ratings_{}_postexclusion.csv"),
}
DIM_PATTERN = re.compile(r"d\d+(?:_round\d+)?")
COLUMNS = ["ParticipantId", "Hit_nr", "Age", "Sex", "Gender"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_dim(dim):
    """"dim3_round2" -> "d3_round2", "d35" -> "d35"."""
    dim = re.sub(r"^dim", "d", dim)
    if not DIM_PATTERN.fullmatch(dim):
        raise ValueError(f"Invalid dimension name: {dim}")
    return dim


def find_files(directory, template, dims=None):
    """Return {dim_label: path} for all (or the selected) dimension files."""
    if dims is None:
        regex = re.compile("^" + re.escape(template).replace(r"\{\}", f"({DIM_PATTERN.pattern})") + "$")
        files = {}
        for path in directory.iterdir():
            match = regex.match(path.name)
            if match:
                files[match.group(1)] = path
        return dict(sorted(files.items()))

    files = {dim: directory / template.format(dim) for dim in dims}
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing result files:\n" + "\n".join(missing))
    return files


def load_trials(files):
    """Concatenate the single-trial files; adds a column with the dimension label."""
    return pd.concat(
        [pd.read_csv(path, usecols=COLUMNS).assign(dim_label=dim) for dim, path in files.items()],
        ignore_index=True,
    )


def describe(series):
    return (
        f"mean = {series.mean():.2f}, SD = {series.std():.2f}, "
        f"min = {series.min():g}, max = {series.max():g}"
    )


def count_table(series):
    counts = series.fillna("missing").value_counts()
    return "\n".join(
        f"    {category}: {n} ({100 * n / counts.sum():.1f}%)" for category, n in counts.items()
    )


# Connect gender categories -> reported groups. Everything not listed here
# (e.g. Non-binary, Agender, Two-spirit, "Additional gender category/identity
# not listed") counts as "other gender".
GENDER_GROUPS = {
    "Woman": "female",
    "Man": "male",
    "Prefer not to say": "not reported",
}


def gender_sentence(gender):
    """Report-style summary; percentages are relative to all participants."""
    groups = gender.map(GENDER_GROUPS).fillna("other")
    groups[gender.isna()] = "not reported"
    counts = groups.value_counts()
    pct = lambda group: 100 * counts.get(group, 0) / len(groups)
    n_not_reported = counts.get("not reported", 0)
    return (
        f"Of these, {pct('female'):.2f}% identified as female, "
        f"{pct('male'):.2f}% as male, and "
        f"{pct('other') + pct('not reported'):.2f}% as other gender or did not report "
        f"their gender (other gender: {pct('other'):.2f}%, "
        f"not reported: {pct('not reported'):.2f}%, n = {n_not_reported})."
    )


def summarize(trials, stage, dims):
    # HITs are numbered within a dimension file, so count (dimension, HIT) pairs.
    trials = trials.assign(hit_id=trials["dim_label"] + "_" + trials["Hit_nr"].astype(str))
    per_participant = trials.groupby("ParticipantId").agg(
        n_hits=("hit_id", "nunique"),
        n_trials=("hit_id", "size"),
        # Age can differ by one year between studies -> average per participant
        age=("Age", lambda age: pd.to_numeric(age, errors="coerce").mean()),
        sex=("Sex", "first"),
        gender=("Gender", "first"),
    )

    lines = [
        f"Participant demographics: {stage}",
        f"Dimensions ({len(dims)}): {', '.join(dims)}",
        "",
        f"N participants: {len(per_participant)}",
        f"N HITs: {trials['hit_id'].nunique()}",
        f"N word trials: {len(trials)}",
        "",
        f"HITs per participant:   {describe(per_participant['n_hits'])}",
        f"Trials per participant: {describe(per_participant['n_trials'])}",
        "",
        f"Age: {describe(per_participant['age'])} "
        f"(missing: {per_participant['age'].isna().sum()})",
        "",
        "Sex:",
        count_table(per_participant["sex"]),
        "",
        "Gender:",
        gender_sentence(per_participant["gender"]),
        "",
        "Gender categories (detail):",
        count_table(per_participant["gender"]),
    ]
    return "\n".join(lines) + "\n", set(per_participant.index)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(selected_dims=SELECTED_DIMS, selected_outdir=SELECTED_OUTDIR):
    dims = None if selected_dims is None else [normalize_dim(d) for d in selected_dims]
    if dims is not None:
        Path(selected_outdir).mkdir(parents=True, exist_ok=True)

    participants = {}
    for stage, (directory, template) in STAGES.items():
        files = find_files(directory, template, dims)
        text, participants[stage] = summarize(load_trials(files), stage, list(files))

        if stage == "post_exclusion":
            n_excluded = len(participants["pre_exclusion"] - participants[stage])
            text += f"\nParticipants fully excluded (no trials left): {n_excluded}\n"

        outdir = directory if dims is None else Path(selected_outdir)
        outpath = outdir / f"demographics_{stage}.txt"
        outpath.write_text(text)
        print(text)
        print(f"-> saved to {outpath}\n")


if __name__ == "__main__":
    main()
