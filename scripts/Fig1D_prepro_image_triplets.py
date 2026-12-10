"""Filter the human image-triplet test sets to the 1388 concepts of the word-triplet data.

For each testset*.txt (indices refer to the 1854 THINGS concepts, ordered as in
unique_id.txt), keep only trials whose three concepts all occur in
triplets/triplets_str2int.txt (1388 concepts, named in triplet_labels_str2int.csv).
Kept trials are re-indexed to the 1388-concept space (0..1387), matching the other
triplet files and embeddings. Filtered files are saved to triplets_img/noise_ceiling_1000.

Note: I used testset3.txt to compute the noise ceiling, as it best matched the way the 
word-triplet noise ceiling set was collected and had second-most trials left 
"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import glob
import os
from os.path import basename, join as pjoin

import numpy as np
import pandas as pd

rootdir = str(ROOT / "data")
indir = pjoin(rootdir, "human_triplets")
outdir = pjoin(rootdir, "triplets_img/noise_ceiling_1388")
os.makedirs(outdir, exist_ok=True)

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
    np.savetxt(outpath, filtered, fmt="%d")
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
np.savetxt(train_outpath, img_filtered, fmt="%d")
print(
    f"\ntrainset.txt: {keep.sum()} of {len(img)} trials contain only words of the word-dataset "
    f"({np.round(keep.mean() * 100, 2)} %) -> {train_outpath}"
)
# previous result: 1727990 triplets (~41%)


"""
Split the img_filtered into 90/10 train/test
"""
from sklearn.model_selection import train_test_split
import os
from os.path import join as pjoin

p_test = 0.05
train_df, test_df = train_test_split(img_filtered, test_size=p_test, random_state=42)

resdir = os.path.join(str(ROOT / "data/triplets_img/train95"))
if not os.path.exists(resdir):
    os.makedirs(resdir)
    
np.savetxt(pjoin(resdir, 'train_90.txt'), train_df, fmt='%d', delimiter=' ')
np.savetxt(pjoin(resdir, 'test_10.txt'), test_df, fmt='%d', delimiter=' ')


p_test = 0.1
train_df, test_df = train_test_split(img_filtered, test_size=p_test, random_state=7)

resdir = os.path.join(str(ROOT / "data/triplets_img/train90"))
if not os.path.exists(resdir):
    os.makedirs(resdir)
    
np.savetxt(pjoin(resdir, 'train_90.txt'), train_df, fmt='%d', delimiter=' ')
np.savetxt(pjoin(resdir, 'test_10.txt'), test_df, fmt='%d', delimiter=' ')