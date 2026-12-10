"""
Uses the THINGS feature norm (Hansen & Hebart, 2022) https://arxiv.org/abs/2202.03753
to find suitable labels for the dimensions
Identifies and visualizes the THINGS-features most strongly and uniquely
associated with a dimension.

"""

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import pandas as pd
import numpy as np
from os.path import join as pjoin
import os
import matplotlib.pyplot as plt
from utils import create_custom_colormap, manually_replace_features

rootdir = str(ROOT)
words = pd.read_csv(pjoin(rootdir, "data/triplets/triplet_labels_str2int.csv"))


def col_to_rgb(row):
    f = row.replace('[', '').replace(']', '').split(', ')
    assert len(f) == 3
    f = [float(x) for x in f]

    # if values are 0–1, scale them
    if max(f) <= 1.0:
        f = [int(x * 255) for x in f]
    else:
        f = [int(x) for x in f]

    return tuple(f)

def gpt3_label_dims(spose50, words, outdir, color_list = None,
                    constant_max_label_size=False, max_font_size=None):
    """
    constant_max_label_size : if True, the largest label has the same font size in
        every word cloud. If max_font_size is None, the size is computed as the
        largest size at which the longest top label still fits the canvas width.
        If False (default), each cloud picks its own largest size (old behavior).
    max_font_size : optional fixed size (only used if constant_max_label_size=True).
        Pass the same value to several calls to share one size across figures.
    """
    import os
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from wordcloud import WordCloud
    from matplotlib import font_manager

    # Liberation Sans: metric-compatible with Arial (Arial is not installed on this server)
    arial_path = font_manager.findfont("Liberation Sans", fallback_to_default=False)
    plt.rcParams["font.family"] = "Liberation Sans"

    features_data = pd.read_csv(str(ROOT / "data/things_feature_norm_matrix.csv"))
    keys = ['Unnamed: 0'] + words.word.tolist()
    features = features_data[keys]
    print(len(features))
    features_df = manually_replace_features(features)

    features = features_df[features_df.keys()[1:]].to_numpy().T
    spose50_length1 = spose50 / np.sum(spose50, axis=0, keepdims=True)
    dimpred = np.dot(spose50_length1.T, features)

    dimpred_new = np.zeros_like(dimpred)
    for i_dim in range(dimpred.shape[0]):
        mean_dimpred = np.mean(np.delete(dimpred, i_dim, axis=0), axis=0)
        dimpred_new[i_dim, :] = dimpred[i_dim, :] - mean_dimpred
    dimpred = dimpred_new
    sortind = np.argsort(dimpred, axis=1)[:, ::-1]

    spose50_length1 = spose50 / np.sum(spose50, axis=0, keepdims=True)
    dimpred = np.dot(spose50_length1.T, features)
    dimpred_new = np.zeros_like(dimpred)
    for i_dim in range(dimpred.shape[0]):
        mean_dimpred = np.mean(np.delete(dimpred, i_dim, axis=0), axis=0)
        dimpred_new[i_dim, :] = dimpred[i_dim, :] - mean_dimpred
    dimpred = dimpred_new
    sortind = np.argsort(dimpred, axis=1)[:, ::-1]

    # --- optional: one common size for the largest label in every cloud ---
    if not constant_max_label_size:
        max_font_size = None  # wordcloud default: largest size that fits, per cloud
    elif max_font_size is None:
        from PIL import ImageFont
        canvas_w = 800 - 20  # canvas width minus a small margin
        ref = 100            # measure text at size 100, then scale
        font = ImageFont.truetype(arial_path, ref)
        top_labels = [features_df['Unnamed: 0'].iloc[sortind[i, 0]]
                      for i in range(spose50.shape[1])]
        widths = [font.getbbox(l)[2] - font.getbbox(l)[0] for l in top_labels]
        max_font_size = int(ref * canvas_w / max(widths))
        print("max_font_size:", max_font_size,
              "| limited by:", top_labels[int(np.argmax(widths))])

    rows = []
    custom_colors = create_custom_colormap(spose50.shape[1])

    def color_func(word, *args, **kwargs):
            return f"rgb({color_rgb[0]}, {color_rgb[1]}, {color_rgb[2]})"
            
    for i_dim in range(spose50.shape[1]):
        
        if color_list is None: 
            color_rgb = (int(custom_colors[i_dim][0] * 255),
                        int(custom_colors[i_dim][1] * 255),
                        int(custom_colors[i_dim][2] * 255))

        else:
            color_rgb = color_list[i_dim]
            
        row = {
            'spose50': f"d{i_dim+1}",
            'color': color_rgb,
            'gpt_feat1': features_df['Unnamed: 0'].iloc[sortind[i_dim, 0]],
            'gpt_feat2': features_df['Unnamed: 0'].iloc[sortind[i_dim, 1]],
            'gpt_feat3': features_df['Unnamed: 0'].iloc[sortind[i_dim, 2]]
        }
        rows.append(row)

        freqs = {features_df['Unnamed: 0'].iloc[sortind[i_dim, j]]: dimpred[i_dim, sortind[i_dim, j]]
                 for j in range(6)}

        wc = WordCloud(width=800, height=800, background_color='white',
                       color_func=color_func, prefer_horizontal=1.0, font_path=arial_path,
                       max_font_size=max_font_size)
        wc.generate_from_frequencies(freqs)
        plt.figure(figsize=(8, 8))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        save_path = os.path.join(outdir, f'dimension_{i_dim+1}.png')
        plt.savefig(save_path)
        plt.close()

    results = pd.DataFrame(rows)
    return results


# Run both versions; word clouds go into one subfolder per version:
#   True  -> largest label has the same font size in every word cloud
#   False -> each word cloud picks its own largest size (wordcloud default)
size_versions = {True: "constant_max_label_size", False: "variable_max_label_size"}

# WORD-DERIVED EMBEDDING (Best model seed = 21)
outdir = pjoin(rootdir, "results/dim_labels_things_feature_norm_w21")

spose50 = np.load(pjoin(rootdir, "data/results/model_0.007/21/weights_sorted.npy"))
color_df = pd.read_csv(str(ROOT / "data/results/dim_labels_hannes_gpt.007_model21_edit.csv")) # color infon added post-hoc (after dimensions were already labeld)
color_df["col_d66"] = color_df["col_d66"].apply(col_to_rgb)
color_lst = color_df["col_d66"].tolist()

for constant_max_label_size, subdir in size_versions.items():
    outdir_v = pjoin(outdir, subdir)
    os.makedirs(outdir_v, exist_ok=True)
    results = gpt3_label_dims(spose50, words, outdir_v, color_lst,
                              constant_max_label_size=constant_max_label_size)
    results.to_csv(pjoin(outdir_v, "dim_labels_things_feature_norm_gpt.007_w21.csv"))

# IMAGE-DERIVED EMBEDDING (Best model seed = 46)
outdir = pjoin(rootdir, "results/dim_labels_things_feature_norm_i46")

spose51 = np.load(pjoin(rootdir, "data/results/model_0.006_img/46/weights_sorted.npy"))
color_df = pd.read_csv(str(ROOT / "data/results/dim_labels_hannes_gpt.006_model46_edit.csv")) # color info added post-hoc (after dimensions were already labeld)
color_df["col_d66"] = color_df["col_d66"].apply(col_to_rgb)
color_lst = color_df["col_d66"].tolist()

for constant_max_label_size, subdir in size_versions.items():
    outdir_v = pjoin(outdir, subdir)
    os.makedirs(outdir_v, exist_ok=True)
    results = gpt3_label_dims(spose51, words, outdir_v,
                              constant_max_label_size=constant_max_label_size)
    results.to_csv(pjoin(outdir_v, "dim_labels_things_feature_norm_gpt.006_i46.csv"))