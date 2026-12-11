from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # wordTriplets repo root
import numpy as np


def labelled_weights_w21_path():
    """Path to a CSV with the word-derived embedding and its words (columns: word, order, d1-d50).

    The file is created in results/ from results/model_0.007/21/weights_sorted.npy and
    data/triplets/triplet_labels_str2int.csv the first time it is needed.
    """
    import pandas as pd

    out_path = ROOT / "results/labels_weights_w21.csv"
    if not out_path.exists():
        weights = np.load(ROOT / "results/model_0.007/21/weights_sorted.npy")
        words = pd.read_csv(ROOT / "data/triplets/triplet_labels_str2int.csv")["word"]
        if len(words) != len(weights):
            raise ValueError(f"{len(words)} words but {len(weights)} rows in weights_sorted.npy")
        df = pd.DataFrame(weights, columns=[f"d{i}" for i in range(1, weights.shape[1] + 1)])
        df.insert(0, "order", np.arange(len(df)))
        df.insert(0, "word", words.values)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return out_path

# GPT-5 RATINGS OF DIMENSION LABELS (Supplementary Fig. 3) ---------------------
GPT_DIR = ROOT / "results/GPT5_w21_explore"


def load_gpt_ratings(path=None, n_runs_expected=3):
    """GPT-5 ratings of all tested dimension labels (created by SI_Fig3_GPT_merge_runs.py).

    Long format with columns label_set ("original" or "revised"), dimension (d1-d50), label, run,
    word, rating. Every label must have n_runs_expected runs.
    """
    import pandas as pd

    ratings = pd.read_csv(path or GPT_DIR / "GPT5_ratings.csv")
    n_runs = ratings.groupby(["label_set", "dimension", "label"])["run"].nunique()
    if (n_runs != n_runs_expected).any():
        raise ValueError(f"Expected {n_runs_expected} runs per label:\n{n_runs[n_runs != n_runs_expected]}")
    return ratings


def gpt_average_zscores(ratings=None):
    """z-score every rating run over objects and average the runs of each label.

    Returns a DataFrame with one row per word (sorted alphabetically) and one column per label,
    with columns as a MultiIndex (label_set, dimension, label).
    """
    if ratings is None:
        ratings = load_gpt_ratings()
    keys = ["label_set", "dimension", "label"]
    by_run = ratings.groupby(keys + ["run"])["rating"]
    z = (ratings["rating"] - by_run.transform("mean")) / by_run.transform(lambda x: x.std(ddof=0))
    return ratings.assign(z=z).groupby(keys + ["word"])["z"].mean().unstack(keys).sort_index()


def gpt_original_label_scores():
    """Averaged z-scored GPT-5 ratings of the original label of each dimension.

    Returns a DataFrame with a "concept" column followed by one column per original label, ordered d1-d50.
    """
    scores = gpt_average_zscores()["original"]
    columns = sorted(scores.columns, key=lambda column: int(column[0][1:]))  # (dimension, label)
    if [dimension for dimension, label in columns] != [f"d{i}" for i in range(1, 51)]:
        raise ValueError("Expected exactly one original label for each of d1-d50")
    table = scores[columns]
    table.columns = [label for dimension, label in columns]
    return table.rename_axis("concept").reset_index()


# PREPROCESSING -----------------------------------------------------------
def extract_data(df, column_name='Submitted Data'):
    import json
    import pandas as pd

    """
    restructure data into right format
    """
    extracted_data = []
    for data_string in df[column_name]:
        start_index = data_string.find('"RT"')
        if start_index != -1:
            json_str = '{' + data_string[start_index:-2]
            try:
                data_dict = json.loads(json_str)
            except json.JSONDecodeError:
                print('error2')
                data_dict = {}
        else:
            data_dict = {}
        extracted_data.append(data_dict)

    extracted_df = pd.DataFrame(extracted_data)
    updated_df = pd.concat([df.reset_index(drop=True), extracted_df.reset_index(drop=True)], axis=1)
    return extracted_df, updated_df


def dropCheater(df):
    import pandas as pd
    orig_len = len(df)
    suffHits = pd.read_csv(ROOT / "results/prepro/group_sufficientHits.csv")
    cheaters = suffHits["Participant"].tolist()
    df = df[~df['ParticipantId'].isin(cheaters)]
    df_clean = df[(df['thresholdexceeded'] != 'true') & (df['sameButton'] != 'true')]
    print(f"{orig_len} HITs before, {len(df_clean)} HITs after exclusion")
    return df_clean, cheaters


def getIds(df, max_count, wid_name='ParticipantId', thr_name='thresholdexceeded', same_name='sameButton'):
    from collections import Counter
    worker_counts = []
    cheated_hit_ids = []
    for i, worker_id in enumerate(df[wid_name]):
        if df[thr_name].iloc[i] == 'true' or df[same_name].iloc[i] == 'true':
            worker_counts.append(worker_id)
            hit_id = df['AssignmentId'].iloc[i]
            cheated_hit_ids.append(hit_id)
    count = Counter(worker_counts)
    workers_to_list = ["{}".format(item) for item, count in count.items() if count >= max_count]
    return workers_to_list, count, cheated_hit_ids


def prepro(df):
    import pandas as pd
    prepro = pd.DataFrame()
    for i, choice in enumerate(df['question']):
        general = {
            'ParticipantId': df['ParticipantId'].iloc[i],
            'Age': df['Age'].iloc[i],
            'Sex': df['Sex'].iloc[i],
            'Gender': df['Gender'].iloc[i],
            'condition': df['condition'].iloc[i],
        }
        rts = df['RT'].iloc[i].split(' ')
        w1 = df['word1'].iloc[i].split(', ')
        w2 = df['word2'].iloc[i].split(', ')
        w3 = df['word3'].iloc[i].split(', ')
        quest = df['question'].iloc[i].split(' ')
        if len(rts) == len(w1) == len(w2) == len(w3) == len(quest) == 30:
            n_trials = len(w1)
            results = pd.DataFrame([general] * n_trials)
            results['word1'] = w1
            results['word2'] = w2
            results['word3'] = w3
            results['choice'] = quest
            prepro = prepro.append(results, ignore_index=True)  # consider pd.concat later
    return prepro


# FIND MOST CONSISTENT MODEL SEED ----------------------------
def find_best_model_seed(basedir, outpath):
    import glob
    import pickle
    import numpy as np
    from os.path import join as pjoin
    from utils_rel import split_half_reliability, find_mean_reliability, plot_reliability_across_seeds, plot_reliability
    from utils_rel import _load_files

    files, identifiers = _load_files(basedir)
    pruned_files = glob.glob(pjoin(basedir, "**/weights_sorted.npy"), recursive=True)
    pruned_files = sorted(pruned_files, key=lambda x: int(x.split("/")[-2]))

    embeddings = []
    n_pruned = {}
    for id, file_path, pruned in zip(identifiers, files, pruned_files):
        arr = np.loadtxt(file_path)
        row_sums = np.sum(arr, axis=1)
        sorted_indices = np.argsort(row_sums)[::-1]
        arr_sort = arr[sorted_indices]
        embeddings.append(arr_sort.T)
        embed_pruned = np.load(pruned)
        n_pruned[id] = embed_pruned.shape[1]

    embeddings = np.stack(embeddings, axis=0)
    reliability_per_dim = split_half_reliability(embeddings, identifiers)

    with open(outpath, 'wb') as file:
        pickle.dump(reliability_per_dim, file)

    mean_reliabilities = find_mean_reliability(reliability_per_dim, n_pruned)
    plot_reliability_across_seeds(mean_reliabilities=mean_reliabilities, out_path=basedir, modality='behavior')
    max_key = max(mean_reliabilities, key=mean_reliabilities.get)
    max_value = mean_reliabilities[max_key]
    print(max_key, max_value)

    seed = max_key
    plot_reliability(
        reliability_per_dim=reliability_per_dim[seed],
        n_pruned=n_pruned[seed],
        n_embeddings=90,
        out_path=basedir,
        modality='behavior')
    print(n_pruned[seed])


# MODEL VALIDATION AND SINGLE-TRIAL PREDICTION ---------------------------------
def compute_similarities(anchor, positive, negative, method, distance_metric='dot'):
    import torch
    if distance_metric == 'dot':
        pos_sim = torch.sum(anchor * positive)
        neg_sim = torch.sum(anchor * negative)
        if method == 'odd_one_out':
            neg_sim_2 = torch.sum(positive * negative)
            return pos_sim, neg_sim, neg_sim_2
        else:
            return pos_sim, neg_sim
    elif distance_metric == 'euclidean':
        pos_sim = -1 * torch.sqrt(torch.sum(torch.square(anchor - positive)))
        neg_sim = -1 * torch.sqrt(torch.sum(torch.square(anchor - negative)))
        if method == 'odd_one_out':
            neg_sim_2 = -1 * torch.sqrt(torch.sum(torch.square(positive - negative)))
            return pos_sim, neg_sim, neg_sim_2
        else:
            return pos_sim, neg_sim
    elif distance_metric == 'cosine':
        # dot product of length-normalized vectors (insensitive to vector norm)
        cos = torch.nn.functional.cosine_similarity
        pos_sim = cos(anchor, positive, dim=-1)
        neg_sim = cos(anchor, negative, dim=-1)
        if method == 'odd_one_out':
            neg_sim_2 = cos(positive, negative, dim=-1)
            return pos_sim, neg_sim, neg_sim_2
        else:
            return pos_sim, neg_sim
    else:
        raise ValueError(f"unknown distance_metric: {distance_metric}")


def predict_odd_one_out_choice(embeddings, test_triplets_with_choice, task='odd_one_out', distance_metric='dot'):
    import torch
    predictions = []
    true_choices = torch.tensor(test_triplets_with_choice[:, 2])
    for triplet in test_triplets_with_choice:
        a, b, c = triplet
        anchor, positive, negative = embeddings[a], embeddings[b], embeddings[c]
        pos_sim, neg_sim, neg_sim_2 = compute_similarities(anchor, positive, negative, method=task, distance_metric=distance_metric)
        total_similarities = torch.tensor([pos_sim + neg_sim_2, pos_sim + neg_sim, neg_sim + neg_sim_2])
        odd_one_out_idx = torch.argmin(total_similarities).item()
        predictions.append(triplet[odd_one_out_idx])
    return torch.tensor(predictions), true_choices


def validate_model(embeddings, test_triplets_with_choice, task, distance_metric):
    import torch
    predictions, true_choices = predict_odd_one_out_choice(embeddings, test_triplets_with_choice, task, distance_metric)
    accuracy = torch.mean((predictions == true_choices).float()).item()
    print(f'Validation Accuracy: {accuracy * 100:.2f}%')
    return accuracy


# RDM AND SPLIT HALF RELIABILITY -------------------------------
def format_results(df):
    data = []
    for i, choice in enumerate(df["choice"]):
        c = int(choice.replace("link", "")) - 1
        data.append([df['word1'].iloc[i], df['word2'].iloc[i], df['word3'].iloc[i], c])
    return data


def digitize_rdm(rdm_raw, n_bins=10):
    import numpy as np
    rdm_bins = [np.percentile(np.ravel(rdm_raw), 100 / n_bins * i) for i in range(n_bins)]
    rdm_vec_digitized = np.digitize(np.ravel(rdm_raw), bins=rdm_bins) * (100 // n_bins)
    rdm_digitized = np.reshape(rdm_vec_digitized, np.shape(rdm_raw))
    return rdm_digitized


def calc_RSM(matrix, digitize=True):
    from sklearn.metrics.pairwise import cosine_similarity
    rsa = cosine_similarity(matrix)
    if digitize:
        rsa = digitize_rdm(rsa, n_bins=10)
    return rsa


def plot_similarity_by_rank(rdm, unique_words, outpath=None, cm='viridis', mask=False, label_size=10):
    import numpy as np
    import seaborn as sns
    from matplotlib import pyplot as plt
    from scipy.stats import rankdata

    plt.figure(figsize=(10, 8), facecolor='none')
    flat_rdm = rdm.flatten()
    ranks = rankdata(flat_rdm, method='average')
    rank_matrix = ranks.reshape(rdm.shape)
    norm_rank_matrix = (rank_matrix - rank_matrix.min()) / (rank_matrix.max() - rank_matrix.min())
    mask_matrix = np.triu(np.ones_like(rdm, dtype=bool)) if mask else None
    ax = sns.heatmap(norm_rank_matrix, annot=False, cmap=cm, xticklabels=unique_words,
                     yticklabels=unique_words, mask=mask_matrix)
    ax.set_facecolor('none')
    ax.tick_params(axis='x', labelsize=label_size)
    ax.tick_params(axis='y', labelsize=label_size)
    if outpath is not None:
        plt.savefig(outpath, dpi=600, transparent=True)
    plt.show()


def plot_similarity(rdm, unique_words, outpath=None, cm='viridis', mask=False, label_size=10):
    import numpy as np
    import seaborn as sns
    from matplotlib import pyplot as plt

    plt.figure(figsize=(10, 8), facecolor='none')
    mask_matrix = np.triu(np.ones_like(rdm, dtype=bool)) if mask else None
    ax = sns.heatmap(rdm, annot=False, cmap=cm, xticklabels=unique_words,
                     yticklabels=unique_words, mask=mask_matrix)
    ax.set_facecolor('none')
    ax.tick_params(axis='x', labelsize=label_size)
    ax.tick_params(axis='y', labelsize=label_size)
    if outpath is not None:
        plt.savefig(outpath, dpi=600, transparent=True)
    plt.show()



def compare_true_predicted_rdm(embedding_filepath, words_filepath, true_RDM60, words60, no_txt=False):
    """Predict the 60x60 RSM from the embedding and correlate it with the measured RSM.

    true_RDM60: measured 60x60 similarity matrix (np.ndarray); words60: its words, in the same order.
    """
    import numpy as np
    import pandas as pd
    import pickle
    from scipy.special import comb


    def squareformq(x):
        return x[np.tril_indices(len(x), -1)]

    def rdm_perm_pvalue(rdm_a, rdm_b, n_perm=10000, seed=2, two_sided=True):
        rng = np.random.default_rng(seed)
        n = rdm_a.shape[0]

        a_vec = squareformq(rdm_a)
        b_vec = squareformq(rdm_b)
        r_obs = np.corrcoef(a_vec, b_vec)[0, 1]

        r_null = np.empty(n_perm, dtype=float)
        for i in range(n_perm):
            perm = rng.permutation(n)
            b_perm = rdm_b[np.ix_(perm, perm)]
            b_perm_vec = squareformq(b_perm)
            r_null[i] = np.corrcoef(a_vec, b_perm_vec)[0, 1]

        if two_sided:
            p = (np.sum(np.abs(r_null) >= np.abs(r_obs)) + 1) / (n_perm + 1)
        else:
            # one-sided: positive association
            p = (np.sum(r_null >= r_obs) + 1) / (n_perm + 1)

        return r_obs, p, r_null


    spose_embedding50 = np.load(embedding_filepath)
    print(spose_embedding50.shape[1], " dimensions")
    if no_txt:
        txt_dims = [7, 9, 18, 24, 27, 31]
        sel_idx = [i for i in range(spose_embedding50.shape[1]) if i not in txt_dims]
        spose_embedding50 = spose_embedding50[:, sel_idx]
        print(f"lexical-semantic dimensions were excluded, N-remain. = {spose_embedding50.shape[1]}")

    dot_product50 = spose_embedding50 @ spose_embedding50.T
    words_data = pd.read_csv(words_filepath)

    words = words_data['word'].tolist()
    n_words = len(words)
    wordposition60 = [words.index(w) for w in words60]

    esim = np.exp(dot_product50)
    cp = np.zeros((n_words, n_words))

    for i in range(n_words):
        for j in range(i + 1, n_words):
            ctmp = np.zeros(n_words)
            for k in wordposition60:
                if k == i or k == j:
                    continue
                ctmp[k] = esim[i, j] / (esim[i, j] + esim[i, k] + esim[j, k])
            cp[i, j] = np.sum(ctmp)

    cp = cp / len(words60)
    cp = cp + cp.T
    np.fill_diagonal(cp, 1)

    def squareformq(X):
        return X[np.tril_indices(len(X), -1)]

    spose_sim60 = cp[np.ix_(wordposition60, wordposition60)]
    c1 = squareformq(spose_sim60)
    c2 = squareformq(true_RDM60)
    r60 = np.corrcoef(c1, c2)[0, 1]

    r60, p_perm, r_null = rdm_perm_pvalue(spose_sim60, true_RDM60, n_perm=10000, seed=2)

    
    # compute CI
    np.random.seed(2)
    n_pairs = int(comb(60, 2))
    rnd = np.random.randint(0, n_pairs, size=(n_pairs, 1000))

    r60_boot = np.zeros(1000)
    for i in range(1000):
        indices = rnd[:, i]
        r60_boot[i] = np.corrcoef(c1[indices], c2[indices])[0, 1]

    r60_z = np.arctanh(r60)
    r60_boot_z = np.arctanh(r60_boot)
    std_z = np.std(r60_boot_z)
    r60_ci95_lower = np.tanh(r60_z - 1.96 * std_z)
    r60_ci95_upper = np.tanh(r60_z + 1.96 * std_z)

    print(f"Correlation (r60): {r60}, p = {float(p_perm)}")
    print(f"95% CI Lower Bound: {r60_ci95_lower}")
    print(f"95% CI Upper Bound: {r60_ci95_upper}")

    return spose_sim60, r60, r60_ci95_lower, r60_ci95_upper, p_perm,


def corr_rdm(rdm1, rdm2):
    import numpy as np
    upper_triangle_indices = np.triu_indices_from(rdm1, k=1)
    flattened_rdm1 = rdm1[upper_triangle_indices]
    flattened_rdm2 = rdm2[upper_triangle_indices]
    correlation_coefficient = np.corrcoef(flattened_rdm1, flattened_rdm2)[0, 1]
    print("Correlation coefficient:", correlation_coefficient)
    return correlation_coefficient


def reorder_and_subsample_rdm(rsm1, labels1, rsm2, labels2):
    import numpy as np
    common_labels = [label for label in labels1 if label in labels2]
    indices1 = [labels1.index(label) for label in common_labels]
    indices2 = [labels2.index(label) for label in common_labels]
    reordered_rsm1 = rsm1[np.ix_(indices1, indices1)]
    reordered_rsm2 = rsm2[np.ix_(indices2, indices2)]
    return reordered_rsm1, reordered_rsm2, common_labels


def get_dnn_feat_mat(words, dnn_feat):
    import numpy as np
    X = {k: dnn_feat[k] for k in dnn_feat.keys()}
    X_clean = {key.replace("_01b", ""): feat for key, feat in X.items()}
    X_matrix = np.array([X_clean[word] for word in words])
    return X_matrix

def get_dnn_1388(dnn, sel_i):
    keys = list(dnn.keys())  

    selected_keys = [keys[i] for i in sel_i]
    selected_arrays = [dnn[key] for key in selected_keys]
    return  np.stack(selected_arrays, axis=0)




def rsa_variance_partitioning(Y, X1, X2, metric='euclidean'):
    import numpy as np
    from sklearn.linear_model import LinearRegression
    """
    Perform Representational Similarity Analysis (RSA) with variance partitioning.
    (assumes Y, X1, X2 are distance matrices already)
    """
    def vectorize_distance_matrix(D):
        idx = np.triu_indices_from(D, k=1)
        return D[idx]

    y_vec = vectorize_distance_matrix(Y)
    x1_vec = vectorize_distance_matrix(X1)[:, None]
    x2_vec = vectorize_distance_matrix(X2)[:, None]
    X_full = np.hstack([x1_vec, x2_vec])

    lm_full = LinearRegression().fit(X_full, y_vec)
    lm1 = LinearRegression().fit(x1_vec, y_vec)
    lm2 = LinearRegression().fit(x2_vec, y_vec)

    r2_full = lm_full.score(X_full, y_vec)
    r2_1 = lm1.score(x1_vec, y_vec)
    r2_2 = lm2.score(x2_vec, y_vec)

    unique1 = r2_full - r2_2
    unique2 = r2_full - r2_1
    shared = r2_1 + r2_2 - r2_full

    return {
        'r2_full': r2_full,
        'r2_w21_only': r2_1,
        'r2_i46_only': r2_2,
        'unique_w21': unique1,
        'unique_i46': unique2,
        'shared': shared,
        'betas': lm_full.coef_,
        'intercept': lm_full.intercept_,
    }




def correlation_with_ci(
    x,
    y,
    method="pearson",
    n_permutations=100_000,
    n_bootstrap=1_000,
    ci=0.95,
    alternative="two-sided",
    random_state=None,
    dropna=False,
):
    
    """
    Compute Pearson or Spearman correlation for 1D inputs, along with:
    - permutation p-value based on shuffling one vector
    - bootstrap confidence interval
    - bootstrap SD and SEM

    Parameters
    ----------
    x, y : array-like
        1D lists, numpy arrays, or pandas Series of equal length.
    method : {"pearson", "spearman"}
        Correlation type.
    n_permutations : int
        Number of label-shuffling permutations for p-value.
    n_bootstrap : int
        Number of bootstrap samples for CI.
    ci : float
        Confidence level, e.g. 0.95 for 95% CI.
    alternative : {"two-sided", "greater", "less"}
        Direction for the permutation p-value.
    random_state : int or None
        Seed for reproducibility.
    dropna : bool
        If True, remove paired missing values.

    Returns
    -------
    results : dict
        Dictionary with correlation estimate, p-value, CI, bootstrap SD, SEM,
        and the full permutation/bootstrap distributions.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr
    
    rng = np.random.default_rng(random_state)

    x = np.asarray(pd.Series(x), dtype=float)
    y = np.asarray(pd.Series(y), dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D.")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")

    if dropna:
        valid = ~(np.isnan(x) | np.isnan(y))
        x = x[valid]
        y = y[valid]

    if len(x) < 3:
        raise ValueError("At least 3 valid paired observations are required.")

    method = method.lower()
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'.")

    alternative = alternative.lower()
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'.")

    def compute_corr(a, b):
        if method == "pearson":
            return pearsonr(a, b).statistic
        return spearmanr(a, b).statistic

    # Observed correlation
    observed_r = compute_corr(x, y)

    # Permutation test: shuffle y relative to x
    permutation_rs = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        y_perm = rng.permutation(y)
        permutation_rs[i] = compute_corr(x, y_perm)

    # Permutation p-value with +1 correction
    if alternative == "two-sided":
        extreme = np.sum(np.abs(permutation_rs) >= abs(observed_r))
    elif alternative == "greater":
        extreme = np.sum(permutation_rs >= observed_r)
    else:  # "less"
        extreme = np.sum(permutation_rs <= observed_r)

    permutation_p = (extreme + 1) / (n_permutations + 1)

    # Bootstrap CI: resample paired observations with replacement
    n = len(x)
    bootstrap_rs = np.empty(n_bootstrap, dtype=float)
    indices = np.arange(n)

    for i in range(n_bootstrap):
        sample_idx = rng.choice(indices, size=n, replace=True)
        x_boot = x[sample_idx]
        y_boot = y[sample_idx]
        bootstrap_rs[i] = compute_corr(x_boot, y_boot)

    alpha = 1.0 - ci
    lower_q = 100 * (alpha / 2.0)
    upper_q = 100 * (1.0 - alpha / 2.0)

    ci_low = np.percentile(bootstrap_rs, lower_q)
    ci_high = np.percentile(bootstrap_rs, upper_q)

    bootstrap_sd = np.std(bootstrap_rs, ddof=1)
    bootstrap_sem = bootstrap_sd / np.sqrt(n_bootstrap)


    return {
        "method": method,
        "n": n,
        "correlation": observed_r,
        "permutation_p_value": permutation_p,
        "alternative": alternative,
        "confidence_level": ci,
        "ci_lower": ci_low,
        "ci_upper": ci_high,
        "bootstrap_sd": bootstrap_sd,
        "bootstrap_sem": bootstrap_sem,
        "n_permutations": n_permutations,
        "n_bootstrap": n_bootstrap,
        "permutation_distribution": permutation_rs,
        "bootstrap_distribution": bootstrap_rs,
    }



# REGRESSIONS -----------------------------------------------------------------

def make_train_test_split(x_matrix, y_matrix, test_size=0.2, random_state=0):
    from sklearn.model_selection import train_test_split
    x_matrix = np.asarray(x_matrix)
    y_matrix = np.asarray(y_matrix)

    n_samples = x_matrix.shape[0]
    if y_matrix.shape[0] != n_samples:
        raise ValueError("x_matrix and y_matrix must have the same number of rows (samples).")

    all_idx = np.arange(n_samples)

    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    x_train = x_matrix[train_idx]
    y_train = y_matrix[train_idx]
    x_test = x_matrix[test_idx]
    y_test = y_matrix[test_idx]

    return x_train, y_train, x_test, y_test, train_idx, test_idx




def linear_regression_matrix(y, x, fit_intercept=True, standardize=True):
    """
    Ordinary least squares regression.

    y: (n_samples,) or (n_samples, 1)
    x: (n_samples, n_features)
    """
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    
    y = np.asarray(y)
    x = np.asarray(x)

    scaler = None
    if standardize:
        scaler = StandardScaler()
        x = scaler.fit_transform(x)

    if fit_intercept:
        ones = np.ones((x.shape[0], 1))
        x_design = np.hstack([ones, x])
    else:
        x_design = x

    # more stable than explicit inverse
    coefs, _, _, _ = np.linalg.lstsq(x_design, y, rcond=None)

    y_pred = x_design @ coefs
    residuals = y - y_pred
    y_mean = np.mean(y, axis=0)
    sst = np.sum((y - y_mean) ** 2, axis=0)
    rss = np.sum(residuals ** 2, axis=0)
    r_squared = 1 - (rss / sst)

    return coefs, r_squared, residuals, y_pred, scaler



def ridge_regression_matrix_cv(
    y_matrix,
    x_matrix,
    alphas=None,
    cv=5,
    x_test=None,
    y_test=None,
    shuffle=True,
    random_state=0,
    n_jobs=None,
    return_test_predictions=False,  # >>> ADDED: optional sixth return value
):
    """
    Fit ridge models to predict each target column in y_matrix from x_matrix.

    Returns per-target:
      - coefs: ridge coefficients (n_features, n_targets) fitted on full training data
      - best_lambdas: selected alpha per target (based on inner CV on training data)
      - train_r2: R^2 on training data (optimistic; uses same data as fit)
      - cv_r2: outer CV R^2 estimate (pipeline + alpha selection evaluated on held-out folds)
      - test_r2: R^2 on provided held-out test set, else np.nan array

    Notes:
      - Uses nested-like evaluation: outer CV uses a RidgeCV inside each fold.
      - If x_test/y_test are provided, the final model (fit on all training data) is scored on them.
      - If return_test_predictions=True, returns a sixth value containing
        predictions of the exact final models used for test_r2.  # >>> ADDED
    """
    import numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score

    # ---- validate + normalize inputs ----
    y_matrix = np.asarray(y_matrix)
    x_matrix = np.asarray(x_matrix)

    if y_matrix.ndim == 1:
        y_matrix = y_matrix.reshape(-1, 1)

    if x_matrix.ndim != 2 or y_matrix.ndim != 2:
        raise ValueError("x_matrix must be 2D and y_matrix must be 2D (or 1D convertible to 2D).")

    n_samples, n_targets = y_matrix.shape
    if x_matrix.shape[0] != n_samples:
        raise ValueError(
            f"Sample mismatch: x_matrix has {x_matrix.shape[0]} rows but y_matrix has {n_samples}."
        )

    n_feats = x_matrix.shape[1]

    if alphas is None:
        alphas = np.logspace(-3, 3, 25)

    else:
        alphas = np.asarray(alphas, dtype=float)
        if alphas.ndim != 1 or alphas.size == 0:
            raise ValueError("alphas must be a non-empty 1D array-like.")

    # optional held-out test set validation
    has_test = (x_test is not None) and (y_test is not None)
    if has_test:
        x_test = np.asarray(x_test)
        y_test = np.asarray(y_test)

        if y_test.ndim == 1:
            y_test = y_test.reshape(-1, 1)

        if x_test.ndim != 2 or y_test.ndim != 2:
            raise ValueError("x_test must be 2D and y_test must be 2D (or 1D convertible to 2D).")

        if x_test.shape[0] != y_test.shape[0]:
            raise ValueError(
                f"Test sample mismatch: x_test has {x_test.shape[0]} rows but y_test has {y_test.shape[0]}."
            )

        if x_test.shape[1] != n_feats:
            raise ValueError(f"Feature mismatch: x_test has {x_test.shape[1]} columns but x_matrix has {n_feats}.")

        if y_test.shape[1] != n_targets:
            raise ValueError(f"Target mismatch: y_test has {y_test.shape[1]} columns but y_matrix has {n_targets}.")

    # ---- outputs ----
    coefs = np.zeros((n_feats, n_targets), dtype=float)
    best_lambdas = np.full(n_targets, np.nan, dtype=float)
    train_r2 = np.full(n_targets, np.nan, dtype=float)
    cv_r2 = np.full(n_targets, np.nan, dtype=float)
    test_r2 = np.full(n_targets, np.nan, dtype=float)  # always an array (no None)

    # Allocate predictions only when explicitly requested
    test_predictions = np.full((x_test.shape[0], n_targets), np.nan, dtype=float) if has_test and return_test_predictions else None


    # ---- CV objects ----
    outer_cv = KFold(n_splits=cv, shuffle=shuffle, random_state=random_state) # tet generalizability
    inner_cv = KFold(n_splits=cv, shuffle=shuffle, random_state=random_state) # train model

    for j in range(n_targets):
        y_train = y_matrix[:, j]

        # model used for outer CV scoring (alpha selected within each training fold)
        cv_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("ridge", RidgeCV(alphas=alphas, cv=inner_cv, scoring="r2")),
            ]
        )

        # outer CV estimate (generalization)
        # scoring uses held-out fold; alpha selection happens inside each fold via RidgeCV
        scores = cross_val_score(
            cv_pipeline, x_matrix, y_train, cv=outer_cv, scoring="r2", n_jobs=n_jobs
        )
        cv_r2[j] = float(np.mean(scores)) # averaged r2 across the CV folds

        # fit on full training data to get coefficients + chosen alpha for this target
        cv_pipeline.fit(x_matrix, y_train)
        chosen_alpha = float(cv_pipeline.named_steps["ridge"].alpha_)
        best_lambdas[j] = chosen_alpha

        # optimistic train R^2
        train_r2[j] = float(cv_pipeline.score(x_matrix, y_train))

        # coefficients in original feature space
        # because we used a scaler, the ridge coef_ is with respect to scaled features.
        # convert back to original feature space for interpretability.
        scaler = cv_pipeline.named_steps["scaler"]
        ridge = cv_pipeline.named_steps["ridge"]

        scale = scaler.scale_.copy()
        scale[scale == 0.0] = 1.0  # avoid divide-by-zero if a feature is constant
        coefs[:, j] = ridge.coef_ / scale

        # optional held-out test score: refit final model on training, score on test
        if has_test:
            final_model = Pipeline(
                steps=[
                    ("scaler", StandardScaler(with_mean=True, with_std=True)),
                    ("ridge", Ridge(alpha=chosen_alpha)),
                ]
            )
            final_model.fit(x_matrix, y_train)

            # Calculate predictions and convert to float64
            predictions = np.asarray(final_model.predict(x_test), dtype=np.float64)

            # Calculate test R2 consistently in float64
            y_test_dim = np.asarray(y_test[:, j], dtype=np.float64)
            test_r2[j] = float(r2_score(y_test_dim, predictions))

            # Save identical predictions
            if return_test_predictions:
                test_predictions[:, j] = predictions

    # Preserve the original 5-value return unless opted in
    if return_test_predictions:
        return coefs, best_lambdas, train_r2, cv_r2, test_r2, test_predictions

    return coefs, best_lambdas, train_r2, cv_r2, test_r2



def ridge_regression_matrix(Y, X, alphas=None, cv=5):
    import numpy as np
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n_samples, n_targets = Y.shape
    _, n_feats = X.shape

    if alphas is None:
        alphas = np.logspace(-3, 3, 25)

    coefs = np.zeros((n_feats, n_targets))
    best_lambdas = np.zeros(n_targets)
    r2_scores = np.zeros(n_targets)

    for j in range(n_targets):
        y = Y[:, j]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(
                alphas=alphas,
                cv=cv,
                scoring="r2"
            ))
        ])

        model.fit(X, y)

        coefs[:, j] = model.named_steps["ridge"].coef_
        best_lambdas[j] = model.named_steps["ridge"].alpha_
        r2_scores[j] = model.score(X, y)

    return coefs, best_lambdas, r2_scores

def plot_rose_inside(scores, labels, title="", cmap="husl", outname=None,
                     vmax=None, vmin=0, bwidth=None, fsize=(6, 6), threshold=None,
                     circle_outline=False, circle_color="lightgray",
                     circle_lw=2, circle_radius=None,
                     spread_petals=True, width_scale=1.15,
                     title_fontsize=27, label_fontsize=8, label_color="auto",
                     label_position=0.60, pad_fraction=0.12):
    import numpy as np
    import seaborn as sns
    from pathlib import Path
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgb

    scores = np.asarray(scores, dtype=float)
    labels = list(labels)
    n = len(labels)

    if scores.ndim != 1 or len(scores) != n or n == 0:
        raise ValueError("scores and labels must have the same nonzero length.")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("scores must contain finite, nonnegative values.")
    if not 0 < label_position < 1:
        raise ValueError("label_position must be between 0 and 1.")
    if not 0 <= pad_fraction < 0.5:
        raise ValueError("pad_fraction must be between 0 and 0.5.")

    upper_limit = np.max(scores) + 0.1 if vmax is None else vmax
    if upper_limit <= vmin:
        raise ValueError("vmax must exceed vmin.")

    palette = sns.color_palette(cmap, n) if isinstance(cmap, str) else list(cmap)
    if len(palette) != n:
        raise ValueError("Provide one color per dimension.")

    # Each dimension retains its original color.
    positions = np.arange(n)

    if spread_petals:
        # Greedily spread the largest petals around the circle.
        sorted_idx = np.argsort(-scores, kind="stable")
        available = list(range(n))
        occupied = []

        for idx in sorted_idx:
            if not occupied:
                pos = 0
            else:
                distances = [
                    min(min(abs(p - q), n - abs(p - q)) for q in occupied)
                    for p in available
                ]
                pos = available[int(np.argmax(distances))]

            positions[idx] = pos
            occupied.append(pos)
            available.remove(pos)

    angles = positions * 2 * np.pi / n
    bar_width = (2 * np.pi / n if bwidth is None else bwidth) * width_scale
    label_threshold = threshold

    # Embed TrueType fonts so PDF labels remain editable text.
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig = plt.figure(figsize=fsize, facecolor="none")
        ax = fig.add_subplot(projection="polar", facecolor="none")
        fig.subplots_adjust(
            left=pad_fraction, right=1 - pad_fraction,
            bottom=pad_fraction, top=1 - pad_fraction
        )

        ax.spines["polar"].set_visible(False)
        ax.grid(False)
        ax.set_axis_off()
        ax.set_ylim(vmin, upper_limit)

        if title:
            ax.set_title(title, fontsize=title_fontsize, pad=20)

        # Draw large petals first so overlapping small petals stay visible.
        draw_order = np.argsort(-scores, kind="stable")
        ax.bar(
            angles[draw_order], scores[draw_order], width=bar_width,
            bottom=0, linewidth=0, edgecolor=None,
            color=[palette[i] for i in draw_order]
        )

        if circle_outline:
            radius = upper_limit if circle_radius is None else circle_radius
            circle_angles = np.linspace(0, 2 * np.pi, 500)
            ax.plot(
                circle_angles, np.full_like(circle_angles, radius),
                color=circle_color, linewidth=circle_lw, zorder=10, clip_on=False
            )

        for angle, height, label, petal_color in zip(angles, scores, labels, palette):
            visible_tip = min(height, upper_limit)
            if visible_tip <= vmin:
                continue
            if height < 0.2:
                continue
            if label_threshold is not None and height <= label_threshold:
                continue

            if isinstance(label_color, str) and label_color == "auto":
                # Calculate relative luminance from linearized RGB.
                rgb = np.asarray(to_rgb(petal_color))
                rgb_linear = np.where(
                    rgb <= 0.04045,
                    rgb / 12.92,
                    ((rgb + 0.055) / 1.055) ** 2.4
                )
                luminance = np.dot(rgb_linear, [0.2126, 0.7152, 0.0722])

                # Choose the label color with the greater contrast.
                contrast_black = (luminance + 0.05) / 0.05
                contrast_white = 1.05 / (luminance + 0.05)
                text_color = "black" if contrast_black >= contrast_white else "white"
            else:
                text_color = label_color

            rotation_deg = np.rad2deg(angle)
            if 90 <= rotation_deg < 270:
                rotation_deg += 180

            # Position within the visible radial length of each petal.
            label_radius = vmin + label_position * (visible_tip - vmin)

            ax.text(
                angle, label_radius, label, ha="center", va="center",
                rotation=rotation_deg, rotation_mode="anchor",
                fontsize=label_fontsize, color=text_color, zorder=20
            )

        if outname is not None:
            outpath = Path(outname).with_suffix(".pdf")
            outpath.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(outpath, format="pdf", transparent=True)

        plt.show()
        plt.close(fig)
        

        




def adjust_color(color, luminance_factor=1.0, saturation_factor=1.0):
    import colorsys
    r, g, b = color
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = max(0.3, min(0.7, l * luminance_factor))
    s = max(0.5, min(1, s * saturation_factor))
    return colorsys.hls_to_rgb(h, l, s)


def create_custom_colormap(n_colors):
    import seaborn as sns
    color_list = []
    base_colors = sns.color_palette("Paired", 12)
    for i in range(n_colors):
        base_color = base_colors[i % len(base_colors)]
        luminance_factor = 0.85 + (i // len(base_colors)) * 0.1
        saturation_factor = 1.0 - (i // len(base_colors)) * 0.05
        adjusted_color = adjust_color(base_color, luminance_factor, saturation_factor)
        color_list.append(adjusted_color)
    return color_list


def manually_replace_features(df):
    replacements = [
        (['colour', 'odour', 'flavour', 'vapour', 'armour', 'moisturise', 'fossilise', 'jewellery', 'jewellry', 'gem stone', 'a gem', 'gestonetone', 'gemstones', 'comes in colors', ' in colour', 'fibre', 'centre'],
         ['color', 'odor', 'flavor', 'vapor', 'armor', 'moisturize', 'fossilize', 'jewelry', 'jewelry', 'gemstone', 'a gemstone', 'gemstone', 'gemstone', 'is colorful', '', 'fiber', 'center']),
        (['is rounded', 'a substance ', 'a kind of ', 'a type of algae', 'a type of animal', 'a type of armour', 'a type of blue', 'a type of brown', 'a type of ceramic material', 'a type of glass', 'a type of lipids', 'a type of oil', 'a type of wool', 'a type of wood', 'produce', 'maked', 'has a rough', 'are small', 'is a small', 'is a small object', 'is large', 'has hair', 'has hair on it', 'has a bumpy texture', 'is a solid', 'is solidified', 'used for furniture'],
         ['is round', '', 'a ', 'an algae', 'an animal', 'an armour', 'is blue', 'is brown', 'a type of ceramic', 'made of glass', 'a lipid', 'an oil', 'made of wool', 'a wood', 'make', 'made', 'is rough', 'is small', 'is small', 'is small', 'is big', 'is hairy', 'is hairy', 'has a bumpy surface', 'is solid', 'is solid', 'used for making furniture']),
        (['looks like a cloud', 'looks like gold', 'looks like grass', 'looks like smoke', 'looks like rock', 'looks like wool', 'has a flowy look', 'has a grainy look', 'has a metallic look', 'has a milky look', 'has a shiny look', 'has a long length', 'belongs to the minerals group', 'a dust', 'is dust', 'made of dust', 'has a powder consistency', 'has a powder form', 'has a powdery consistency', 'has a powdery feel', 'has a powdery form', 'has a powdery surface', 'has a powdery texture', 'has powder', 'is powder', 'a powdery substance', 'made of powder', 'made of metal', 'used for clothing', 'used to make clothes', 'used for coins', 'used for rings', 'used for jewelry', 'used for furniture', 'used for jewellery', 'used for walls', 'used for roads', 'used for necklaces', 'has holes', 'has a hole', 'has a hole in the middle', 'has holes in it', 'centre', 'used to wrap'],
         ['is cloudy', 'is golden', 'is grassy', 'is smoky', 'is rocky', 'is woolen', 'is flowy', 'is grainy', 'is metallic', 'is milky', 'is shiny', 'is long', 'a mineral', 'is dusty', 'is dusty', 'is dusty', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'is powdery', 'a powder', 'a powder', 'is metallic', 'used for making clothes', 'used for making clothes', 'used for making coins', 'used for making rings', 'used for making jewelry', 'used for making furniture', 'used for making jewelry', 'used for making walls', 'used for making roads', 'used for making necklaces', 'has a hole/has holes', 'has a hole/has holes', 'has a hole/has holes', 'has a hole/has holes', 'center', 'used for wrapping']),
        (['is rectangular in shape', 'has a rectangular shape', 'has a shape of square', 'has a round shape'],
         ['is rectangular', 'is rectangular', 'has a square shape', 'is round']),
        (['has many colors', 'has many colors of the rainbow', 'has many colors of the rainbow in one stone', 'has colors of the rainbow', 'has different colors', 'has colors', 'has color', 'comes in colors', 'comes in different colors', 'comes in many colors', 'comes in many colors and', 'comes in various colors', 'comes in a variety of colors', 'a mixture of colors', 'have different colors', 'has pretty colors', 'has many colors', 'has different colors in it', 'has different colors and', 'has different colors', 'has colors', 'has color', 'found in different colors', 'dyed different colors', 'comes in many colors', 'comes in different colors', 'comes in a variety of colors'],
         ['is colorful']),
        (['gemstonetonetone', 'gemstonetone', 'dustyyy', 'dustyy', 'powderyyy', 'powderyy'],
         ['gemstone', 'gemstone', 'dusty', 'dusty', 'powdery', 'powdery'])
    ]
    replacement_dict = {}
    for old_values, new_values in replacements:
        replacement_dict.update(dict(zip(old_values, new_values)))
    df['Unnamed: 0'] = df['Unnamed: 0'].replace(replacement_dict)
    merged_df = df.groupby('Unnamed: 0', as_index=False).max()
    return merged_df




# Unique vs. Shared Dimension Plot -----------------------------
def parse_color(dim_color_str):
    """
    Safely parse the color string. If it's empty, NaN, or fails, return "black".
    If it's already a list/tuple of length 3 or 4, return it directly.
    """
    import pandas as pd
    import ast
    
    # If it's already a list or tuple, just check its length
    if isinstance(dim_color_str, (list, tuple)):
        return dim_color_str if len(dim_color_str) in (3, 4) else "black"

    if pd.isna(dim_color_str):
        return "black"
    if isinstance(dim_color_str, str) and dim_color_str.strip() == "[]":
        return "black"
    
    try:
        color_candidate = ast.literal_eval(dim_color_str)
        if isinstance(color_candidate, (list, tuple)) and len(color_candidate) in (3, 4):
            return color_candidate
    except Exception:
        pass

    return "black"



    
# PLOTS_---------------
def plot_top_img(weights_path, labels_path, outdir, labeld_weights_path):
    import os
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    from PIL import Image

    reference_images_dir = str(ROOT / "data/reference_images")
    os.makedirs(outdir, exist_ok=True)

    w = np.load(weights_path)
    labels = pd.read_csv(labels_path)

    c = [f"d{i+1}" for i in range(w.shape[1])]
    wdf = pd.DataFrame(w, columns=c)
    res = pd.concat([labels, wdf], axis=1)
    res.to_csv(labeld_weights_path)

    for column in res.columns[2:]:
        top_20 = res[column].nlargest(20).index
        top_words = res.loc[top_20, 'word'].tolist()

        fig, axes = plt.subplots(nrows=4, ncols=5, figsize=(15, 12))
        axes = axes.flatten()

        for ax, word in zip(axes, top_words):
            img_path = os.path.join(reference_images_dir, f"{word}.jpg")
            try:
                img = Image.open(img_patxh)
                ax.imshow(img)
            except Exception as e:
                print(f"Error loading image for word '{word}' from {img_path}: {e}")
                ax.text(0.5, 0.5, "Image not found", fontsize=12,
                        ha="center", va="center", color="red")
            ax.set_title(word, fontsize=8)
            ax.axis("off")

        for ax in axes[len(top_words):]:
            ax.axis("off")

        fig.suptitle(f"Top 20 images for feature {column}", fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        save_path = os.path.join(outdir, f"{column}.png")
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved plot for feature {column} to {save_path}")


