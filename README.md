# wordTriplets

Analysis code for *Shared and Distinct Multidimensional Mental Representations of Object Nouns and Object Images* (Stoinski, Zhuang, Hartwigsen, Baker, & Hebart).

## Setup

1. **Clone this repository.**

   ```bash
   git clone https://github.com/LauraStoinski/wordTriplets.git
   cd wordTriplets
   ```

2. **Download the data** from Zenodo (https://doi.org/10.5281/zenodo.25048794) and place the folders `data/`, `experiments/`, and `results/` in the repository root, next to `scripts/`:

   ```
   wordTriplets/
   ├── data/          # input data (triplets, labels, norms, embeddings)
   ├── experiments/   # behavioral data collected in this study
   ├── results/       # SPoSE models and dimension labels; outputs of the scripts are written here
   └── scripts/
   ```

3. **Create the Python environment** (Python 3.8):

   ```bash
   conda env create -f scripts/environment.yml
   conda activate wordtriplets
   ```

4. **Download the SPoSE model code** into the repository root, as a folder called `SPoSE`. The SPoSE embeddings were trained with this code (`scripts/Fig1B_run_spose.py` calls `SPoSE/train.py`).

   ```bash
   git clone https://github.com/ViCCo-Group/SPoSE.git
   ```

   `Fig1B_run_spose.py` trains the word-derived embedding with 72 random seeds (λ = 0.007, 90 initial dimensions; see the script for all settings) and writes each run to `results/model_0.007/<seed>/`. The most reproducible run is then selected with `find_best_model_seed` in `scripts/utils.py` (seed 21 for the word-derived and seed 46 for the image-derived embedding). The trained models used in the paper are included in the Zenodo `results/` folder, so retraining is not required to reproduce the analyses.


5. **Optional, only needed for scripts that query OpenAI models** (GPT-4o captions, caption embeddings, GPT-5 dimension ratings): set the environment variable `OPENAI_API_KEY`.

## Running the analyses

Script names start with the figure they belong to (e.g. `Fig1C_interrater_reliability.py`, `SI_Fig7_no_lex_visual.py`). Python scripts can be run from any folder; notebooks (`.ipynb`) must be run from within `scripts/`. All outputs are written to `results/`.

Some scripts use outputs of other scripts and must be run after them:

- `SI_Fig7_no_lex_visual.py` creates the embeddings without lexical-form or visual dimensions, used by `Fig4A_RSA_embeddings.py` and `Fig4B_triplet_prediction_cosine.py`.
- `Fig1D_extract_DINOv2.py` and `Fig1D_extract_caption_embedding.py` create the DINOv2 and caption embeddings, used by `Fig4A_RSA_embeddings.py`, `Fig4B_triplet_prediction_cosine.py`, and `Fig5_dim_decoding.py`.
- `Fig5_dim_decoding.py` creates the decoding results used by `Fig5_dim_decoding_signifcance.py` and `Fig5_dim_decoding_plot.ipynb`.
