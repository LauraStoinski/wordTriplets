"""Plot the highest-correlating label per dimension as one horizontal bar chart (PDF).

For dimensions whose label was validated in more than one round, the label with the
highest correlation is shown. The d8 correlation is sign-inverted (see load_correlations).
Layout:
  - all dimensions go into a single figure,
  - bars run horizontally (dimensions on the y axis, correlation on the x axis),
  - y tick labels are d1 ... d50, and the tested label is written inside each bar.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import argparse
import csv
import math
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BAR_COLOR = "#b3b3b3"


def strip_prefix(text, prefix):
    """Python 3.8-compatible str.removeprefix."""
    return text[len(prefix):] if text.startswith(prefix) else text


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def is_step1_weighted(score):
    return normalize(score) in {"step1weightedscoremean", "step1weighted"}


def is_step2(score):
    return re.search(r"step2(?!\d)", normalize(score)) is not None


def is_missing(text):
    return (text or "").strip().lower() in {"", "nan", "na", "n/a", "none", "null"}


def read_value(text, path):
    value = float(text)
    if not math.isfinite(value) or not -1 <= value <= 1:
        raise ValueError(f"Expected a value between -1 and 1 in {path.name}, got {text!r}")
    return value


def dimension_key(identifier):
    match = re.fullmatch(r"d(\d+)(.*)", identifier)
    if not match:
        raise ValueError(f"Unrecognized dimension identifier: {identifier}")

    suffix = tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", match[2]) if part
    )
    return int(match[1]), suffix


def load_correlations(directory):
    records = []
    matched = set()

    for path in sorted(directory.glob("correlations_connect_spose_d*.csv")):
        identifier = strip_prefix(path.stem, "correlations_connect_spose_")
        dimension, _ = dimension_key(identifier)
        ratings = directory / f"3b_ratings_{identifier}_postexclusion_average.csv"

        if not ratings.exists():
            print(f"Skipping {path.name}: missing {ratings.name}")
            continue

        labels = {row["Dimension"].strip() for row in read_csv(ratings)}
        if len(labels) != 1 or not next(iter(labels)):
            raise ValueError(f"Expected one nonempty Dimension label in {ratings.name}")
        label = next(iter(labels))
        seen = set()

        for row in read_csv(path):
            if row["dimension"].strip() not in {identifier, f"d{dimension}"}:
                raise ValueError(f"Dimension mismatch in {path.name}: {row['dimension']}")

            score = row["score"].strip()
            kind = row["correlation_type"].strip()
            raw_value = row["correlation"]

            if is_step1_weighted(score) and is_missing(raw_value):
                continue

            key = (score, kind)
            if key in seen:
                raise ValueError(f"Duplicate {key} in {path.name}")
            seen.add(key)

            value = read_value(raw_value, path)

            if dimension == 8:
                # d8 ("one-syllable words"): participants rated the number of syllables (1-4),
                # so higher ratings mean more syllables. The correlation is sign-inverted so
                # that, as for all other dimensions, positive values indicate agreement.
                value = -value

            records.append((identifier, dimension, label, score, kind, value))

        matched.add(identifier)

    for path in sorted(directory.glob("3b_ratings_d*_postexclusion_average.csv")):
        identifier = path.name[len("3b_ratings_"):-len("_postexclusion_average.csv")]
        if identifier not in matched:
            print(f"No matching SPoSE correlation file for {path.name}")

    if not records:
        raise ValueError(f"No matching correlations and ratings found in {directory}")

    return sorted(records, key=lambda row: dimension_key(row[0]))


def load_reliability(directory, identifiers, reliability_column=None):
    reliability = {}
    prefix = "4_split_half_reliability_"
    paths = sorted(directory.glob(f"{prefix}*.csv"))

    # "corrected" and "raw" automatically match the metric to each plot.
    # An exact CSV header selects just that metric.
    mode = reliability_column or "corrected"
    if mode in {"corrected", "raw"}:
        suffix = "sb_mean" if mode == "corrected" else "r_mean"
        metric_columns = {kind: f"{kind}_{suffix}" for kind in ("pearson", "spearman")}
    elif mode in {"pearson_sb_mean", "spearman_sb_mean", "pearson_r_mean", "spearman_r_mean"}:
        metric_columns = {mode.split("_")[0]: mode}
    else:
        raise ValueError(f"Unknown reliability column or mode: {mode!r}")

    for path in paths:
        # Taking the full suffix keeps d8 and d8_round2 separate.
        identifier = strip_prefix(path.stem, prefix)
        if identifier not in identifiers:
            continue

        rows = read_csv(path)
        if not rows:
            continue

        required = {"rating", *metric_columns.values()}
        missing = required.difference(rows[0])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

        step2_rows = [row for row in rows if is_step2(row["rating"])]
        if not step2_rows:
            ratings = sorted({row["rating"] for row in rows})
            raise ValueError(
                f"No Step 2 row recognized in {path.name}. "
                f"Values in the 'rating' column: {ratings}"
            )
        if len(step2_rows) > 1:
            ratings = [row["rating"] for row in step2_rows]
            raise ValueError(f"Multiple Step 2 rows in {path.name}: {ratings}")

        row = step2_rows[0]
        for kind, column in metric_columns.items():
            if not is_missing(row[column]):
                reliability[(identifier, kind)] = read_value(row[column], path)

    print(f"Loaded {len(reliability)} split-half reliability estimates.")
    return reliability


def select_best_labels(records):
    """Keep one round per dimension; records must share score and correlation type."""
    best = {}
    for row in sorted(records, key=lambda row: dimension_key(row[0])):
        dimension = row[1]
        if dimension not in best or row[5] > best[dimension][5]:
            best[dimension] = row
    return [best[dimension] for dimension in sorted(best)]


def describe(values):
    """Mean, median, SD (sample, n - 1), min and max of a list of correlations."""
    if not values:
        return "n = 0"
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return (
        f"n = {len(values)}, mean = {statistics.mean(values):.3f}, "
        f"median = {statistics.median(values):.3f}, SD = {sd:.3f}, "
        f"min = {min(values):.3f}, max = {max(values):.3f}"
    )


def summarize_correlations(records, reliability, output_dir):
    """Save summary statistics across all dimensions (not split into pages),
    using the same best label per dimension as the plots."""
    weighted_scores = {
        (identifier, normalize(kind)): value
        for identifier, _, _, score, kind, value in records
        if is_step1_weighted(score)
    }
    plots = sorted({
        (score, kind) for _, _, _, score, kind, _ in records
        if not is_step1_weighted(score)
    })

    lines = [
        "Correlations across all dimensions (best label per dimension, as in the plots).",
        "d8 is sign-corrected. SD is the sample SD (n - 1).",
    ]
    for score, kind in plots:
        selected = select_best_labels([row for row in records if row[3:5] == (score, kind)])
        kind_key = normalize(kind)
        identifiers = [row[0] for row in selected]

        lines += [
            "",
            f"== {score} ({kind}) ==",
            f"Dimensions: {', '.join(identifiers)}",
            f"Correlation with SPoSE (bars): {describe([row[5] for row in selected])}",
        ]

        if is_step2(score):
            weighted = [weighted_scores[(i, kind_key)] for i in identifiers
                        if (i, kind_key) in weighted_scores]
            rel = [reliability.get((i, kind_key), reliability.get((i, ""))) for i in identifiers]
            rel = [value for value in rel if value is not None]
            lines += [
                f"Step 1 weighted with SPoSE (black dots): {describe(weighted)}",
                f"Step 2 split-half reliability (blue dots): {describe(rel)}",
            ]

    path = output_dir / "postexclusion_best_labels_correlation_summary.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}")


def plot_correlations_vertical(records, reliability, output_dir):
    weighted_scores = {
        (identifier, normalize(kind)): value
        for identifier, _, _, score, kind, value in records
        if is_step1_weighted(score)
    }
    plots = sorted({
        (score, kind) for _, _, _, score, kind, _ in records
        if not is_step1_weighted(score)
    })

    for score, kind in plots:
        rows = select_best_labels([row for row in records if row[3:5] == (score, kind)])
        step2 = is_step2(score)
        kind_key = normalize(kind)
        positions = list(range(len(rows)))

        figure, axis = plt.subplots(figsize=(7, max(6, len(rows) * 0.28)), facecolor="white")
        bar_values = [row[5] for row in rows]
        bar_label = "Step 2 ratings" if step2 else score
        axis.barh(positions, bar_values, height=0.8, color=BAR_COLOR, label=bar_label, zorder=2)

        # Tested label inside each bar, starting just right of zero.
        for y, row in zip(positions, rows):
            axis.text(0.01, y, row[2], ha="left", va="center", fontsize=17,
                      color="black", zorder=3, clip_on=False)

        plotted_values = bar_values.copy()
        if step2:
            weighted_x, weighted_y = [], []
            reliability_x, reliability_y = [], []

            for y, row in zip(positions, rows):
                identifier = row[0]
                weighted = weighted_scores.get((identifier, kind_key))
                rel = reliability.get((identifier, kind_key), reliability.get((identifier, "")))

                # Center a lone dot. Separate paired dots just enough to show both.
                # Step 1 weighted dots are disabled; with them re-enabled, use the
                # commented offset line instead so paired dots don't overlap.
                # offset = 0.12 if weighted is not None and rel is not None else 0.0
                offset = 0.0
                # if weighted is not None:
                #     weighted_x.append(weighted)
                #     weighted_y.append(y - offset)
                if rel is not None:
                    reliability_x.append(rel)
                    reliability_y.append(y + offset)

            # Step 1 weighted ratings (black dots), disabled for now:
            # if weighted_x:
            #     axis.scatter(weighted_x, weighted_y, s=18, color="black",
            #                  label="Step 1 weighted", zorder=4, clip_on=False)
            if reliability_x:
                axis.scatter(reliability_x, reliability_y, s=18, color="tab:blue",
                             label="Step 2 split-half reliability", zorder=4, clip_on=False)

            plotted_values.extend(weighted_x)
            plotted_values.extend(reliability_x)

        axis.set_yticks(positions)
        axis.set_yticklabels([f"d{row[1]}" for row in rows], fontsize=22)
        axis.set_ylim(positions[-1] + 0.75, positions[0] - 0.75)  # d1 on top
        axis.set_xlim(-0.2 if min(plotted_values) < 0 else 0, 1)
        axis.set_xlabel("Correlation coefficient" if step2 else f"{kind.capitalize()} correlation")
        axis.set_ylabel("Dimension")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(False)
        figure.tight_layout()

        stem = f"postexclusion_best_labels_{score}_{kind}_all_horizontal"
        path = output_dir / f"{stem}.pdf"
        figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {path} ({len(rows)} labels)")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results_dir = (ROOT / "experiments/dim_label_validation/results")
    parser.add_argument("--input-dir", type=Path, default=results_dir / "post_exclusion")
    parser.add_argument("--output-dir", type=Path, default=results_dir / "plots_final")
    parser.add_argument("--reliability-column", help="Exact CSV header containing the reliability estimate")
    parser.add_argument("--summary", action="store_true", help="Also write the summary statistics text file")
    args = parser.parse_args()

    records = load_correlations(args.input_dir)
    identifiers = {row[0] for row in records}
    reliability = load_reliability(args.input_dir, identifiers, args.reliability_column)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_correlations_vertical(records, reliability, output_dir)
    if args.summary:
        summarize_correlations(records, reliability, output_dir)


if __name__ == "__main__":
    main()
