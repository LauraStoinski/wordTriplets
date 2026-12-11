"""Prepare the word- and image-triplet data for SPoSE training.

Part 1 - Word triplets
    Reorder each trial of experiments/triplet_collection/2_wordTriplets_main_clean.csv so that
    the odd one out is in the last column, replace words by integer labels (alphabetical order,
    saved to data/triplets/triplet_labels_str2int.csv), and save all trials to
    data/triplets/triplets_str2int.txt. Then split them into 95/5 train/test (lambda search,
    data/triplets/train95) and 90/10 train/test (final model, data/triplets/train90).

Part 2 - Image triplets
    For each testset*.txt (indices refer to the 1854 THINGS concepts, ordered as in
    unique_id.txt), keep only trials whose three concepts all occur in
    triplets/triplets_str2int.txt (1388 concepts, named in triplet_labels_str2int.csv).
    Kept trials are re-indexed to the 1388-concept space (0..1387), matching the other
    triplet files and embeddings. Filtered files are saved to triplets_img/noise_ceiling_1388.
    The main image-triplet dataset (trainset.txt) is filtered the same way and split into
    95/5 (data/triplets_img/train95) and 90/10 (data/triplets_img/train90) train/test sets.

    Note: I used testset3.txt to compute the noise ceiling, as it best matched the way the
    word-triplet noise ceiling set was collected and had second-most trials left

SPoSE expects the files to be called train_90.txt and test_10.txt, also for the 95/5 split.

Existing output files are not overwritten unless OVERWRITE = True.
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import glob
import os
from os.path import basename, join as pjoin

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OVERWRITE = False  # set to True to replace existing output files

rootdir = str(ROOT / "data")


def save_txt(path, arr):
    """np.savetxt (space-separated integers) that does not overwrite existing files by default."""
    if os.path.exists(path) and not OVERWRITE:
        print(f"{path} exists, not overwritten (set OVERWRITE = True to replace it)")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, arr, fmt="%d", delimiter=" ")


# =============================================================================
# Part 1 - Word triplets
# =============================================================================
word_outdir = pjoin(rootdir, "triplets")
data = pd.read_csv(str(ROOT / "experiments/triplet_collection/2_wordTriplets_main_clean.csv"))

# choice is "link1"/"link2"/"link3" -> the corresponding word is the odd one out
words = data[["word1", "word2", "word3"]].to_numpy()
choice_idx = data["choice"].str.replace("link", "").astype(int).to_numpy() - 1
data["oddone"] = words[np.arange(len(data)), choice_idx]

# Reorder each triplet: col_0 = anchor_1, col_1 = anchor_2, col_2 = odd one out
mask_word1 = data["word1"] == data["oddone"]
mask_word2 = data["word2"] == data["oddone"]
trip = pd.DataFrame({
    "wordA": np.where(mask_word1, data["word2"], data["word1"]),
    "wordB": np.where(mask_word1, data["word3"], np.where(mask_word2, data["word3"], data["word2"])),
    "oddone": data["oddone"],
})

# Integer labels in alphabetical order of the words
unique_words = sorted(set(trip["wordA"]) | set(trip["wordB"]) | set(trip["oddone"]))
string_to_int = {word: idx for idx, word in enumerate(unique_words)}
trip_int = trip.apply(lambda col: col.map(string_to_int))

labels_path = pjoin(word_outdir, "triplet_labels_str2int.csv")
if os.path.exists(labels_path) and not OVERWRITE:
    print(f"{labels_path} exists, not overwritten (set OVERWRITE = True to replace it)")
else:
    os.makedirs(word_outdir, exist_ok=True)
    pd.DataFrame(list(string_to_int.items()), columns=["word", "integer"]).to_csv(labels_path, index=False)
save_txt(pjoin(word_outdir, "triplets_str2int.txt"), trip_int.values)
print(f"Word triplets: {len(trip_int)} trials, {len(unique_words)} concepts")

# 95/5 split for the lambda search
train_df, test_df = train_test_split(trip_int, test_size=0.05, random_state=42)
save_txt(pjoin(word_outdir, "train95", "train_90.txt"), train_df.values)
save_txt(pjoin(word_outdir, "train95", "test_10.txt"), test_df.values)

# 90/10 split for the final model
train_df, test_df = train_test_split(trip_int, test_size=0.1, random_state=42)
save_txt(pjoin(word_outdir, "train90", "train_90.txt"), train_df.values)
save_txt(pjoin(word_outdir, "train90", "test_10.txt"), test_df.values)


# =============================================================================
# Part 2 - Image triplets
# =============================================================================
indir = pjoin(rootdir, "human_triplets")  # image triplets of Hebart et al. (2020, 2023), 1854-concept indices
outdir = pjoin(rootdir, "triplets_img/noise_ceiling_1388")

# 1854 THINGS concepts: index -> word
words_1854 = np.loadtxt(pjoin(rootdir, "dims49/unique_id.txt"), dtype=str)

# 1388 concepts used in the word-triplet task: word -> index
labels = pd.read_csv(pjoin(rootdir, "triplets/triplet_labels_str2int.csv"))
word_to_1388 = dict(zip(labels["word"], labels["integer"]))

# Only concepts that actually appear in the word triplets
word_triplets = np.loadtxt(pjoin(rootdir, "triplets/triplets_str2int.txt"), dtype=int)
used_1388 = set(np.unique(word_triplets))
if used_1388 != set(range(len(labels))):
    raise ValueError("triplets_str2int.txt does not use exactly the concepts in triplet_labels_str2int.csv")

# Map 1854 index -> 1388 index (-1 if the concept is not part of the word triplets)
map_1854_to_1388 = np.array(
    [word_to_1388[w] if w in word_to_1388 and word_to_1388[w] in used_1388 else -1 for w in words_1854]
)
print(f"{np.sum(map_1854_to_1388 >= 0)} of {len(words_1854)} concepts are part of the word triplets\n")

for path in sorted(glob.glob(pjoin(indir, "testset*.txt"))):
    triplets = np.loadtxt(path, dtype=int)
    mapped = map_1854_to_1388[triplets]
    keep = np.all(mapped >= 0, axis=1)
    filtered = mapped[keep]

    outpath = pjoin(outdir, basename(path))
    save_txt(outpath, filtered)
    print(f"{basename(path)}: {keep.sum()} of {len(triplets)} trials left -> {outpath}")




"""
Now subsample the main image-triplet dataset (trainset.txt) to only include the 1388 words,
re-indexed to the 1388-concept space, using the same mapping as above.
"""

train_outdir = pjoin(rootdir, "triplets_img")
img = np.loadtxt(pjoin(indir, "trainset.txt"), dtype=int)
img_mapped = map_1854_to_1388[img]
keep = np.all(img_mapped >= 0, axis=1)
img_filtered = img_mapped[keep]

train_outpath = pjoin(train_outdir, "trainset.txt")
save_txt(train_outpath, img_filtered)
print(
    f"\ntrainset.txt: {keep.sum()} of {len(img)} trials contain only words of the word-dataset "
    f"({np.round(keep.mean() * 100, 2)} %) -> {train_outpath}"
)
# previous result: 1727990 triplets (~41%)


"""
Split img_filtered into 95/5 train/test (lambda search) and 90/10 train/test (final model)
"""
train_df, test_df = train_test_split(img_filtered, test_size=0.05, random_state=42)
save_txt(pjoin(rootdir, "triplets_img/train95", "train_90.txt"), train_df)
save_txt(pjoin(rootdir, "triplets_img/train95", "test_10.txt"), test_df)

train_df, test_df = train_test_split(img_filtered, test_size=0.1, random_state=7)
save_txt(pjoin(rootdir, "triplets_img/train90", "train_90.txt"), train_df)
save_txt(pjoin(rootdir, "triplets_img/train90", "test_10.txt"), test_df)
