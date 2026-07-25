# The promise of self-supervised and active learning for Strong Lens discovery: `Astronomaly` applied to KiDS

Code used to produce the analysis and results in the paper. It implements the
pipeline described in the Methodology and Results sections: self-supervised
feature learning with BYOL, active-learning-based candidate search with
Astronomaly, similarity search in feature space, and the final candidate
classification and figures.

**Candidate catalogues:** [10.5281/zenodo.19552016](https://doi.org/10.5281/zenodo.19552016)

## Abstract

Strong gravitational lenses (SGLs) are rare systems whose discovery currently
relies primarily on supervised machine learning methods trained on large
simulated datasets. We present the first application of Astronomaly:PROTEGE
to SGL discovery, demonstrating that a human-in-the-loop active learning
framework can efficiently identify lenses in large imaging surveys without
the need for simulated training data. We consider a sample of 3.7 million
bright galaxies from the Kilo-Degree Survey (KiDS) DR4. Feature
representations are extracted using a convolutional neural network
pre-trained on the ImageNet dataset and subsequently fine-tuned on KiDS data
using the self-supervised Bootstrap Your Own Latent (BYOL) framework. Within
the embedding of these representations, the active learning loop of
Astronomaly iteratively selects the most informative systems for expert
inspection. A total of 3,000 objects are inspected across multiple rounds,
yielding 34 high-quality (grade A/B) SGL candidates. On the basis that these
systems occupy similar regions in the learned feature space, we expand this
sample through nearest-neighbour similarity analysis. Including the active
learning discoveries, we identify a total of 140 grade A/B candidates and
more than 1,000 additional lower-confidence systems (grade C). Among the A/B
candidates, 81 are newly identified, while ~20% of previously known KiDS
lenses are recovered. These results demonstrate strong potential for
next-generation surveys such as Euclid, Roman, and Rubin's Legacy Survey of
Space and Time. With approximately 60% of the high-quality candidates newly
reported, this approach complements supervised methods by reducing reliance
on simulations and enabling the discovery of a diverse population of SGLs.

## Pipeline overview

1. **Feature extraction (`Feature_extraction/`)** — a ResNet18, pre-trained on
   ImageNet, is fine-tuned with the self-supervised `BYOL` framework
   (`run_byol.py`) on the G+24 evaluation sample, then used to extract feature
   embeddings for the full KiDS DR4 bright-galaxy sample. `utils_plot.py`
   holds the UMAP/embedding plotting helpers used during training.

   Note: `run_byol.py` is a standalone BYOL training pipeline, **separate from
   the BYOL integration shipped inside `Astronomaly:Protege`**. As this is the
   first application of Astronomaly to SGL detection, feature extraction was
   evaluated independently of the AL framework rather than relying on
   Protege's built-in BYOL support (see paper Sec. "SGL finding with
   Astronomaly"). Astronomaly is used here only for the AL loop and labelling
   front-end (step 2).

2. **Active-learning search (`astronomaly/`)** — the `Astronomaly:Protege`
   active-learning framework (Lochner et al. 2021, 2024). We use its AL loop,
   Gaussian Process scoring, and labelling front-end; feature extraction and
   preprocessing are supplied independently (step 1 above, using `run_byol.py`
   rather than Protege's own BYOL implementation).
   `astronomaly/scripts/dr4_all.py` and `astronomaly/scripts/astronomaly_scripted.py`
   are the entry points used to run the AL loop, first on the evaluation
   sample to tune hyperparameters, then on the full ~3.7M-galaxy DR4 sample.

3. **Hyperparameter evaluation (`notebooks/Recalls_51k_automatic.ipynb`)** —
   compares AL configurations (batch size, exploration parameter tau, scoring
   strategy: trained vs. acquisition score) against known-lens recovery on
   the evaluation sample. Produces the recall-vs-rank and tau-sweep figures.

4. **Similarity search (`similarity_search.py`, `interactive_umap_panel.py`)**
   — for each grade A/B candidate found by AL, `similarity_search.py`
   retrieves its 512 nearest neighbours in feature space (k-NN, Euclidean
   distance), which are then presented via an interactive mosaic grading
   interface (`interactive_umap_panel.py`, a Panel/Bokeh app: one click
   grades A, two grades B, three grades C) for rapid expert re-inspection.
   `similarity_search.py` is extracted from the original analysis notebook,
   with the exploratory/plotting cells around it removed.

   **How it's used** (paper Sec. "Similarity search"): this is run once per
   confidence tier of AL-stage candidates, producing one neighbours file
   per tier --

   ```python
   from similarity_search import build_neighbors_json_for_queries

   # df_query: expert-graded candidates for one tier, e.g. grade A only,
   # or grade B+C -- see the three example calls at the bottom of the script.
   build_neighbors_json_for_queries(
       df_full=df_full,          # full sample pool (ID + PCA feature columns)
       df_query=df_query,        # the tier's candidates to search neighbours for
       features=features,
       k_neighbors=512,          # matches Stein et al. 2022, for direct comparison
       neighbors_json_path="neighbors_A.json",
   )
   ```

   The resulting JSON (query ID -> list of 512 neighbour IDs) is then loaded
   by `interactive_umap_panel.py`, which serves an interactive mosaic of each
   query's neighbours for expert re-grading:

   ```
   panel serve interactive_umap_panel.py --port 5006 \
       --allow-websocket-origin=localhost:5006
   ```

   Experts click through the mosaic (one click = grade A, two = grade B,
   three = grade C) to re-classify each neighbour; previously known lenses
   are highlighted in the display. All candidates identified this way are
   then re-evaluated for consistency, as described in the paper.

   Note: the `data/pca_features.parquet` bundled here is the ~51k
   evaluation-sample feature space (used for the hyperparameter tuning in
   step 3), not the full ~3.7M-galaxy DR4 feature space the paper's actual
   similarity search and full-DR4 initial AL seed points (step 5) were
   computed against -- that file is far larger and wasn't available outside
   the original compute environment. The code above is the exact logic used;
   results/seed points reproduced against the bundled file are illustrative
   of the method, not a byte-for-byte match to the paper's exact
   neighbours/seeds.

5. **UMAP projection (`plot_umap.py`, `data/`)** — the full-sample UMAP
   embedding coloured by trained score, with known and newly found A/B
   candidates overlaid (the "umap_with_arrows" figure). Extracted from the
   results notebook as a standalone, runnable script, with the data it needs
   included in `data/`: `umap_embedding.parquet` (ID, UMAP1/2, trained score,
   human label for the full ~3.7M-galaxy sample), `pca_features.parquet`
   (the PCA-reduced BYOL feature space, used to reproduce the 10 initial AL
   seed points), and `expert_grades.csv` (final grades and origin per
   candidate). The "farthest known lenses" annotation arrows in the paper
   figure require a separate NN-distance analysis and are not reproduced
   here (`df_far_umap=None`); the rest of the figure is exact.

6. **Results and figures (`notebooks/Plots_interpretation_grades_experts.ipynb`)**
   — combines the AL and similarity-search outputs into the final expert
   classifications, the candidate table (also released via Zenodo), and the
   mosaic/probability-density summary figures. `plot_umap.py` above covers
   the UMAP figure specifically as a lighter-weight alternative to running
   this full notebook.

## What's not included

Input data (KiDS DR4 imaging, evaluation-sample cutouts) is not included —
KiDS DR4 is public via the KiDS website, and the candidate catalogues
produced by this work are on Zenodo (see the paper's Data Availability
statement). Pre-existing cutouts from prior work that were only reformatted,
not generated, for this analysis are likewise not included here.

## Requirements

`astronomaly` (this repo vendors the version used, with the BYOL/PCA
extensions described in the paper), PyTorch, `byol-pytorch`, `kornia`,
scikit-learn, UMAP-learn, pandas, and (for the interactive NN interface)
`panel`/`bokeh`.
