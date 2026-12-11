"""
Identify sets of the word-triplet task that were potentially not completed conscientiously (Methods, Fig. 1A).

Data quality was evaluated daily during data collection, after each batch. For each submitted set of
30 trials, the task itself (Word_OddOneOut.html) recorded two flags:
    thresholdexceeded  at least 5 trials completed in less than 900 ms, or at least 10 trials completed in
                       less than 1,200 ms (choices made too quickly to have been considered sufficiently)
    sameButton         the word in the same screen position (left, middle, or right) was selected as the
                       odd one out in more than 20 of the 30 trials (same response option chosen repeatedly)
Flagged sets were removed from the analyses (participants were still paid for them). Participants with at
least MAX_FLAGGED_SETS flagged sets within one batch were excluded from further participation, and all of
their responses were removed.

This script applies these criteria to the raw Connect export of one batch and reports how many sets and
participants are affected. It does not save or print any participant or assignment identifiers. During data
collection, participants meeting the exclusion criterion were added to a list of participants who could not
take part in later batches; this list, like the raw exports, is not shared.

Usage:
    python scripts/1E_triplet_exclusion.py <raw Connect export of one batch (.csv)>
"""

import json
import sys

import numpy as np
import pandas as pd

MAX_FLAGGED_SETS = 3  # flagged sets within one batch at which a participant is excluded


def extract_data(df, column_name="Submitted Data"):
    """Parse the task data (RTs, triplets, choices, flags) that Connect stores as a JSON string per set."""
    extracted_data = []
    for data_string in df[column_name]:
        start_index = data_string.find('"RT"')
        data_dict = {}
        if start_index != -1:
            try:
                data_dict = json.loads("{" + data_string[start_index:-2])
            except json.JSONDecodeError:
                print("Warning: could not parse the submitted data of one set")
        extracted_data.append(data_dict)
    extracted_df = pd.DataFrame(extracted_data)
    return pd.concat([df.reset_index(drop=True), extracted_df.reset_index(drop=True)], axis=1)


def flag_sets(data, max_flagged_sets=MAX_FLAGGED_SETS):
    """Return the flagged sets and the participants to exclude.

    flagged:   boolean Series, True for sets meeting the response-time or same-position criterion
    excluded:  boolean Series, True for all sets of participants with >= max_flagged_sets flagged sets
    """
    rt_flag = data["thresholdexceeded"] == "true"
    same_flag = data["sameButton"] == "true"
    flagged = rt_flag | same_flag
    n_flagged = flagged.groupby(data["ParticipantId"]).sum()
    excluded_participants = n_flagged.index[n_flagged >= max_flagged_sets]
    excluded = data["ParticipantId"].isin(excluded_participants)
    return rt_flag, same_flag, flagged, excluded, n_flagged


def main(path):
    raw = pd.read_csv(path)
    raw = raw[raw["Status"] != "Returned"]  # sets returned to Connect without being completed
    data = extract_data(raw)

    rt_flag, same_flag, flagged, excluded, n_flagged = flag_sets(data)
    sets_per_excluded = data[excluded].groupby("ParticipantId").size()
    flags_per_flagged_participant = n_flagged[n_flagged > 0]
    removed = flagged | excluded

    print(f"Submitted sets: {len(data):,} from {data['ParticipantId'].nunique():,} participants")
    print(f"Flagged sets: {int(flagged.sum()):,} "
          f"(response-time criterion: {int(rt_flag.sum()):,}, same-position criterion: {int(same_flag.sum()):,})")
    if len(flags_per_flagged_participant):
        print(f"Participants with at least one flagged set: {len(flags_per_flagged_participant):,} "
              f"(flagged sets per participant: M = {flags_per_flagged_participant.mean():.2f}, "
              f"SD = {flags_per_flagged_participant.std(ddof=0):.2f})")
    print(f"Participants excluded (>= {MAX_FLAGGED_SETS} flagged sets in this batch): {len(sets_per_excluded):,}")
    if len(sets_per_excluded):
        print(f"  their sets in this batch: {int(sets_per_excluded.sum()):,} "
              f"(M = {np.mean(sets_per_excluded):.2f}, SD = {np.std(sets_per_excluded):.2f} per participant)")
    print(f"Sets removed (flagged or from excluded participants): {int(removed.sum()):,}")
    print(f"Sets remaining: {int((~removed).sum()):,}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
