"""
Demographics of the odd-one-out word triplet dataset (Connect / CloudResearch; Methods, Fig. 1A).

Prints all demographic information (participant numbers, age, gender/sex breakdown and triplet counts)
before and after exclusion, the interrater-consistency set, checks of the data collection and exclusion
procedure, and the resulting Methods text. The output is also saved to results/triplet_demographics.txt.

Inputs (experiments/triplet_collection/):
    2_wordTriplets_main_clean.csv, 2_wordTriplets_60x60_clean.csv
        triplet judgments after exclusion (provided on Zenodo)
    1_wordTriplets_main.csv, 1_wordTriplets_60x60.csv, group_sufficientHits.csv, raw_main/, raw_60x60/
        triplet judgments before exclusion, list of excluded participants, and raw Connect exports.
        These are not shared; if they are missing, only the after-exclusion part is computed.

Twenty triplets in the interrater-consistency condition were judged only once (filler trials, not
part of the 1,000 repeatedly sampled triplets). As in Fig1C_interrater_reliability.py and the manuscript,
they are counted as part of the main dataset.
"""
import glob
import json
import os
from math import comb
from pathlib import Path
from os.path import join as pjoin
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
PREPRO = str(ROOT / "experiments/triplet_collection")
RAW = {"main": pjoin(PREPRO, "raw_main"), "60x60": pjoin(PREPRO, "raw_60x60")}
N_WORDS, N_WORDS_FULL = 1388, 60
# exclusion criteria as implemented in Word_OddOneOut.html / 1E_triplet_exclusion.py
RT1, RT1_N, RT2, RT2_N = 900, 5, 1200, 10   # >=5 trials <900 ms or >=10 trials <1200 ms within a set
SAME_N = 20                                  # same response position chosen in >20 of 30 trials
MAX_FLAGGED_SETS = 3
OUTFILE = str(ROOT / "results/triplet_demographics.txt")

COLS = ["ParticipantId", "Age", "Sex", "Gender", "condition", "word1", "word2", "word3"]
CONDITIONS = {0: "main", 1: "interrater consistency", 2: "fully sampled 60 words"}
AGE_MIN, AGE_MAX = 18, 100  # plausible age range
REST = ["agender", "two-spirit", "not listed", "prefer not to say"]  # labels for the 'Rest' group


def load(files):
    df = pd.concat([pd.read_csv(pjoin(PREPRO, f), usecols=COLS) for f in files], ignore_index=True)
    return move_single_interrater_triplets(df)


def move_single_interrater_triplets(df):
    """Interrater-condition triplets judged only once are filler trials: count them as main triplets."""
    combination = df[["word1", "word2", "word3"]].apply(lambda r: tuple(sorted(r)), axis=1)
    is_ir = df["condition"] == 1
    counts = combination[is_ir].value_counts()
    single = is_ir & combination.isin(counts.index[counts == 1])
    df = df.copy()
    df.loc[single, "condition"] = 0
    print(f"{int(single.sum())} single-judgment interrater triplets counted as main triplets")
    return df


def pct(n, total):
    return f"{n:,} ({100 * n / total:.1f}%)"


def demographics(df, label):
    # one row per participant; age averaged as some participants report ages 1 year apart across batches
    p = df.groupby("ParticipantId").agg(age=("Age", "mean"), sex=("Sex", "first"), gender=("Gender", "first"))
    n = len(p)
    g = p["gender"].value_counts()
    st = dict(n=n, woman=int(g.get("Woman", 0)), man=int(g.get("Man", 0)), nb=int(g.get("Non-binary", 0)))
    st["rest"] = n - st["woman"] - st["man"] - st["nb"]
    plaus = p.age[(p.age >= AGE_MIN) & (p.age <= AGE_MAX)]
    st.update(age_m=p.age.mean(), age_sd=p.age.std(), age_m_pl=plaus.mean(), age_sd_pl=plaus.std(),
              n_implaus=n - len(plaus), implaus=sorted(p.age[~p.age.index.isin(plaus.index)].round().astype(int)),
              n_trials=len(df))
    for c in CONDITIONS:
        st[f"trials_{c}"] = int((df.condition == c).sum())

    lines = [f"===== {label} =====",
             f"Participants: N = {n:,}",
             f"Age (all):                        M = {st['age_m']:.2f}, SD = {st['age_sd']:.2f}, "
             f"range = {p.age.min():.0f}-{p.age.max():.0f}",
             f"Age (without implausible ages):   M = {st['age_m_pl']:.2f}, SD = {st['age_sd_pl']:.2f}, "
             f"N = {len(plaus):,}, range = {plaus.min():.0f}-{plaus.max():.0f}",
             f"  implausible ages (<{AGE_MIN} or >{AGE_MAX}): {st['n_implaus']} (ages: {st['implaus']})",
             "",
             "Gender (self-reported):"]
    lines += [f"  {k:<48} {pct(v, n)}" for k, v in g.items()]
    lines += ["Gender, grouped:",
              f"  {'Women':<48} {pct(st['woman'], n)}",
              f"  {'Men':<48} {pct(st['man'], n)}",
              f"  {'Non-binary':<48} {pct(st['nb'], n)}",
              f"  {'Rest (' + ', '.join(REST) + ')':<48} {pct(st['rest'], n)}",
              "",
              "Sex:"]
    lines += [f"  {k:<48} {pct(v, n)}" for k, v in p["sex"].value_counts().items()]

    lines += ["", f"Triplet judgments: {len(df):,}"]
    for c, name in CONDITIONS.items():
        sub = df[df.condition == c]
        lines.append(f"  {name:<24} {len(sub):>10,} judgments, {sub.ParticipantId.nunique():,} participants")
    return lines, st


def interrater(df):
    sub = df[df.condition == 1]
    counts = sub[["word1", "word2", "word3"]].apply(lambda r: tuple(sorted(r)), axis=1).value_counts()
    rep = counts  # the 1,000 repeated triplets (single-judgment fillers were moved to the main dataset)
    st = dict(n=len(rep), min=int(rep.min()), max=int(rep.max()), m=rep.mean(), sd=rep.std(),
              n_judg=int(rep.sum()))
    lines = ["===== INTERRATER CONSISTENCY SET (after exclusion) =====",
             f"  {st['n']:,} triplets with {st['min']}-{st['max']} judgments each "
             f"(M = {st['m']:.2f}, SD = {st['sd']:.2f}), {st['n_judg']:,} judgments"]
    return lines, st


def gender_text(s, long=False):
    f = lambda k: f"{100 * s[k] / s['n']:.1f}%"
    if long:
        return (f"{f('woman')} identified as female, {f('man')} as male, {f('nb')} as non-binary, and {f('rest')} "
                "identified as another gender or preferred not to report their gender")
    return f"{f('woman')} female, {f('man')} male, {f('nb')} non-binary, {f('rest')} other gender or prefer not to say"


def methods_text(pre, post, ir, plausible_only=False):
    a = "_pl" if plausible_only else ""
    pre_text = "" if pre is None else (
        "To collect object word similarity judgments, we recruited "
        f"{pre['n']:,} participants via the online crowdsourcing platform Connect by CloudResearch "
        f"(Hartman et al., 2023). Of these, {gender_text(pre, long=True)}. "
        f"The mean age was M = {pre['age_m' + a]:.2f} (SD = {pre['age_sd' + a]:.2f}).\n")
    return pre_text + (
        f"After exclusion, {post['n']:,} participants remained ({gender_text(post)}) with a mean age of "
        f"{post['age_m' + a]:.2f} years (SD = {post['age_sd' + a]:.2f}). "
        f"Exclusion left us with {post['n_trials']:,} triplet judgments of which {post['trials_0']:,} belonged to "
        f"the main dataset, {post['trials_1']:,} to the interrater consistency dataset (see below), and "
        f"{post['trials_2']:,} to the fully sampled dataset of the 60 words (see below). In the interrater "
        f"consistency dataset, each of the {ir['n']:,} triplets received between {ir['min']} and {ir['max']} "
        f"judgments (M = {ir['m']:.2f}, SD = {ir['sd']:.2f})."
    )


def load_raw_sets():
    """One row per submitted set (HIT), as in prepro_triplet_data.ipynb (returned HITs dropped,
    only sets with 30 complete trials)."""
    frames = []
    for cond, d in RAW.items():
        for f in sorted(glob.glob(pjoin(d, "*.csv"))):
            x = pd.read_csv(f)
            x["batch"] = f
            frames.append(x)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["Status"] != "Returned"].reset_index(drop=True)

    def parse(s):
        i = s.find('"RT"')
        try:
            return json.loads("{" + s[i:-2]) if i != -1 else {}
        except json.JSONDecodeError:
            return {}
    raw = pd.concat([raw, pd.DataFrame([parse(s) for s in raw["Submitted Data"]])], axis=1)
    raw = raw[raw["RT"].notna()]
    ok = raw.apply(lambda r: all(len(str(r[c]).split(sep)) == 30 for c, sep in
                                 [("RT", " "), ("word1", ", "), ("word2", ", "), ("word3", ", "), ("question", " ")]), axis=1)
    raw = raw[ok].copy()
    ts = pd.to_datetime(raw["StartTime (Europe/Berlin)"], format="%m/%d/%Y %I:%M:%S %p")
    raw["day_us"] = ts.dt.tz_localize("Europe/Berlin").dt.tz_convert("America/New_York").dt.date
    return raw


def methods_checks(sets, pre_df):
    lines = ["===== METHODS CHECKS (raw data, before exclusion) ====="]

    # sets per participant / per day / per batch
    n_sets = sets.groupby("ParticipantId").size()
    per_day = sets.groupby(["ParticipantId", "day_us"]).size()
    per_batch = sets.groupby(["ParticipantId", "batch"]).size()
    lines += [f"Sets (HITs of 30 trials): {len(sets):,} = {len(sets) * 30:,} triplet judgments",
              f"Sets per participant: M = {n_sets.mean():.2f}, SD = {n_sets.std():.2f}, "
              f"range = {n_sets.min()}-{n_sets.max()}",
              f"Data collection: {sets.day_us.min()} to {sets.day_us.max()} ({sets.day_us.nunique()} days, US Eastern), "
              f"{sets.batch.nunique()} batches, {sets.groupby('day_us').batch.nunique().min()}-"
              f"{sets.groupby('day_us').batch.nunique().max()} batches per day",
              f"Sets per participant per batch: max = {per_batch.max()}; participant-batches with >8 sets: "
              f"{int((per_batch > 8).sum())} of {len(per_batch):,}",
              f"Sets per participant per day:   max = {per_day.max()}; participant-days with >8 sets: "
              f"{int((per_day > 8).sum())} of {len(per_day):,}",
              "  -> the limit of 8 sets applied per batch, not per day (several batches were released per day)",
              ""]

    # design
    trip = lambda d: d[["word1", "word2", "word3"]].apply(lambda r: tuple(sorted(r)), axis=1).value_counts()
    ir = trip(pre_df[pre_df.condition == 1]); ir_rep = ir[ir > 1]
    full = trip(pre_df[pre_df.condition == 2])
    lines += [f"Possible triplets of {N_WORDS} words: {comb(N_WORDS, 3):,}",
              f"Possible triplets of {N_WORDS_FULL} words: {comb(N_WORDS_FULL, 3):,} (x2 = {2 * comb(N_WORDS_FULL, 3):,})",
              f"Main dataset collected: {int((pre_df.condition == 0).sum()):,} judgments",
              f"Interrater set collected: {len(ir_rep):,} triplets, {ir_rep.min()}-{ir_rep.max()} judgments each "
              f"(M = {ir_rep.mean():.2f}), {ir_rep.sum():,} judgments",
              f"60-word set collected: {int((pre_df.condition == 2).sum()):,} judgments, {len(full):,} of "
              f"{comb(N_WORDS_FULL, 3):,} unique triplets; judgments per triplet: "
              f"{ {int(k): int(v) for k, v in full.value_counts().sort_index().items()} }",
              ""]

    # exclusion
    rts = sets["RT"].apply(lambda r: np.array(r.split(), dtype=float))
    rt_flag = rts.apply(lambda x: (np.sum(x < RT1) >= RT1_N) | (np.sum(x < RT2) >= RT2_N))
    same_flag = sets["sameButton"] == "true"
    assert (rt_flag == (sets["thresholdexceeded"] == "true")).all()
    flag = rt_flag | same_flag
    n_flag = flag.groupby(sets.ParticipantId).sum()
    listed = n_flag.index.isin(set(pd.read_csv(pjoin(PREPRO, "group_sufficientHits.csv")).Participant))
    kept_ids = set(sets[~flag & ~sets.ParticipantId.isin(n_flag.index[listed])].ParticipantId)
    lines += [f"Flagged sets: RT criterion {int(rt_flag.sum()):,}, same-button criterion (>{SAME_N}/30 same position) "
              f"{int(same_flag.sum())}, either {int(flag.sum()):,} (same-button only: {int((same_flag & ~rt_flag).sum())})",
              f"Participants with >= {MAX_FLAGGED_SETS} flagged sets (whole data): {int((n_flag >= MAX_FLAGGED_SETS).sum())}",
              f"Participants on exclusion list (group_sufficientHits.csv): {int(listed.sum())}",
              f"  of these with >= {MAX_FLAGGED_SETS} flagged sets: {int(((n_flag >= MAX_FLAGGED_SETS) & listed).sum())}, "
              f"with fewer: {int(((n_flag < MAX_FLAGGED_SETS) & listed).sum())} "
              f"(flagged sets: { {int(k): int(v) for k, v in n_flag[(n_flag < MAX_FLAGGED_SETS) & listed].value_counts().sort_index().items()} })",
              f"Participants with >= {MAX_FLAGGED_SETS} flagged sets NOT on list: "
              f"{int(((n_flag >= MAX_FLAGGED_SETS) & ~listed).sum())} "
              f"({len(kept_ids & set(n_flag.index[(n_flag >= MAX_FLAGGED_SETS) & ~listed]))} of them remain in the clean data "
              f"with their unflagged sets) -> daily check counted flags only within the latest batch",
              f"Participants with 1-{MAX_FLAGGED_SETS - 1} flagged sets, not on list: "
              f"{int(((n_flag >= 1) & (n_flag < MAX_FLAGGED_SETS) & ~listed).sum())} (only their flagged sets removed)",
              f"Participants remaining: {len(kept_ids):,}"]
    return lines


if __name__ == "__main__":
    post_df = load(["2_wordTriplets_main_clean.csv", "2_wordTriplets_60x60_clean.csv"])
    post_lines, post = demographics(post_df, "AFTER EXCLUSION")
    ir_lines, ir = interrater(post_df)

    pre_files = ["1_wordTriplets_main.csv", "1_wordTriplets_60x60.csv"]
    has_pre = all(os.path.exists(pjoin(PREPRO, f)) for f in pre_files + ["group_sufficientHits.csv"])
    has_raw = all(glob.glob(pjoin(d, "*.csv")) for d in RAW.values())
    if has_pre:
        pre_df = load(pre_files)
        pre_lines, pre = demographics(pre_df, "BEFORE EXCLUSION")
    else:
        pre_df, pre = None, None
        pre_lines = ["===== BEFORE EXCLUSION =====", "Pre-exclusion files not found in "
                     f"{PREPRO} (not shared); skipped."]
    if has_pre and has_raw:
        check_lines = methods_checks(load_raw_sets(), pre_df)
    else:
        check_lines = ["===== METHODS CHECKS =====", "Raw Connect exports or pre-exclusion files not found "
                       "(not shared); skipped."]

    out = (pre_lines + [""] + post_lines + [""] + ir_lines + [""] + check_lines + ["",
           "===== METHODS TEXT (age incl. all participants) =====", methods_text(pre, post, ir), "",
           f"===== METHODS TEXT (age without implausible ages <{AGE_MIN} or >{AGE_MAX}) =====",
           methods_text(pre, post, ir, plausible_only=True)])
    text = "\n".join(out)
    print(text)
    os.makedirs(os.path.dirname(OUTFILE), exist_ok=True)
    with open(OUTFILE, "w") as f:
        f.write(text + "\n")
    print(f"\nSaved to {OUTFILE}")
