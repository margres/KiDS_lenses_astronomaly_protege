# The promise of self-supervised and active learning for Strong Lens discovery: `Astronomaly` applied to KiDS

Code used to produce the analysis and results in the paper. It implements the
pipeline described in the Methodology and Results sections: self-supervised
feature learning with BYOL, active-learning-based candidate search with
Astronomaly, similarity search in feature space, and the final candidate
classification and figures.

**Candidate catalogues:** [10.5281/zenodo.19552016](https://doi.org/10.5281/zenodo.19552016)

**Built on Astronomaly:** the active-learning engine in `astronomaly/` is a
modified copy of [MichelleLochner/astronomaly](https://github.com/MichelleLochner/astronomaly)
(Lochner & Bassett 2021; PROTEGE: Lochner et al. 2024), the general-purpose
human-in-the-loop anomaly detection framework this work applies to strong
lens discovery for the first time. Most of the code in that folder is
theirs, not ours — see `astronomaly/LICENSE` (BSD 3-Clause) and the note
below on what was added/changed for this paper.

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
   active-learning framework (Lochner et al. 2021, 2024), vendored here with
   the modifications used for this paper: KiDS-specific FITS/RGB data
   loading (`data_management/image_reader.py`) and the Gaussian Process
   scoring/EI acquisition described in paper Sec. "User interest prediction
   with Gaussian Processes" (`anomaly_detection/gaussian_process.py`). We use
   its AL loop, GP scoring, and labelling front-end; feature extraction and
   preprocessing are supplied independently (step 1 above, using
   `run_byol.py` rather than Protege's own BYOL implementation).
   `astronomaly/scripts/dr4_all.py` and `astronomaly/scripts/astronomaly_scripted.py`
   are the user-written entry points (not modifications to the library
   itself) that run the AL loop, first on the evaluation sample to tune
   hyperparameters, then on the full ~3.7M-galaxy DR4 sample.

3. **Hyperparameter evaluation (`plot_recall_figures.py`)** — compares AL
   configurations (batch size, exploration parameter tau, scoring strategy:
   trained vs. acquisition score) against known-lens recovery on the
   evaluation sample. Produces the recall-vs-rank figure (Fig.
   "recall_side_by_side") and the tau-sweep figure (Fig. "tau_plot"), reading
   the `ml_scores_<n>*.csv` / `<recalls_filename>_<n>.npz` files each AL run
   (from step 2) writes into its own output folder. Extracted from the
   original analysis notebook, keeping only the recall-calculation
   (`recall`, `recall_HQ`, `create_recall_files`) and plotting
   (`plot_from_different_folders_fixed_n`, `plot_parameter_scan_fixed_n`)
   code actually used for the paper figures — verified by re-running it
   against the original run folders and confirming a pixel-for-pixel match
   to the published figures.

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

   `knn_click_labeler.py` is a standalone alternative to the browser-based
   panel above -- a Tkinter desktop app (`KNNSelector`) that lets an expert
   click through the same neighbour mosaics locally, without a browser or
   `panel serve`.

   **Requirements:** `pip install pillow numpy` (Tkinter itself ships with
   Python on macOS/Windows; on Linux install your distro's `python3-tk`
   package, e.g. `apt install python3-tk`).

   **Files it expects**, all read from the same directory as the script:
   - `neighbors_A.json` / `neighbors_B_C.json` -- from `similarity_search.py`
     (at least one must be present).
   - `knn_cutouts/` -- a folder of `<ID>.png` cutouts, one per query and
     neighbour ID referenced in the JSON files above (not included here --
     these are the actual KiDS image cutouts, not part of this code repo).
   - `data/expert_grades.csv` -- already in this repo; used for both the
     query ordering and the per-object `final_grade`/`origin` metadata shown
     next to each tile.
   - `selected_neighbors.csv`, `reviewed_queries.csv` -- progress/output
     files; created automatically on first save, no need to provide them.

   **Run:** `python3 knn_click_labeler.py [--cols N] [--rows M]`. Click a
   tile to cycle grade A -> B -> C -> ungraded; "Done" marks the current
   query reviewed and advances. `Ctrl+S` saves, `Ctrl+Q` saves and quits,
   arrow keys move between queries.

   **Packaging as a standalone app** (no Python install needed to run it):
   `pip install pyinstaller && pyinstaller --onedir --windowed
   --name KNNSelector knn_click_labeler.py`, then copy `knn_cutouts/`,
   `neighbors_*.json`, and `data/expert_grades.csv` into the resulting
   `dist/KNNSelector/` folder next to the built executable.

   Note: the full ~3.7M-galaxy PCA feature space (`PCA_Decomposer_output.parquet`,
   3,695,703 objects x 24 components, ~420MB compressed) this actually
   searched over is not included here — too large for this repo. The
   function above is the exact, verified logic (tested against the real
   data); point `features` at your own copy of that file to run it at full
   scale.

5. **UMAP projection (`plot_umap.py`, `data/`)** — the full-sample UMAP
   embedding coloured by trained score, with known and newly found A/B
   candidates overlaid (the "umap_with_arrows" figure). Extracted from the
   results notebook as a standalone, runnable script, with the data it needs
   included in `data/`: `umap_embedding.parquet` (ID, UMAP1/2, trained score,
   human label for the full ~3.7M-galaxy sample) and `expert_grades.csv`
   (final grades and origin per candidate). The 10 initial AL seed IDs are
   hardcoded in the script — they're the deterministic result of sorting the
   full PCA feature space (above) along its first component, confirmed
   present in `umap_embedding.parquet`, so no need to ship that large file
   just for this. The "farthest known lenses" annotation arrows in the paper
   figure require a separate NN-distance analysis and are not reproduced
   here (`df_far_umap=None`); the rest of the figure is exact.

6. **Results and figures** — the final expert classifications, candidate
   table (also released via Zenodo), and the mosaic/probability-density
   summary figures were produced in a large, exploratory analysis notebook
   not included here. `plot_umap.py` (above) and `similarity_search.py`
   (step 4) cover the UMAP and nearest-neighbour pieces of that notebook as
   standalone, verified scripts; the candidate-table/mosaic-generation code
   may be extracted similarly in the future.

## What's not included

Input data (KiDS DR4 imaging, evaluation-sample cutouts) is not included —
KiDS DR4 is public via the KiDS website, and the candidate catalogues
produced by this work are on Zenodo (see the paper's Data Availability
statement). Pre-existing cutouts from prior work that were only reformatted,
not generated, for this analysis are likewise not included here.

## Requirements

`astronomaly` (this repo vendors the version used, with the modifications
described above), PyTorch, `byol-pytorch`, `kornia`, scikit-learn,
UMAP-learn, pandas, `seaborn` (for `plot_recall_figures.py`), and (for the
interactive NN interface) `panel`/`bokeh`/`datashader`/`holoviews`.

## Environment variables

Several scripts read local-data paths from environment variables instead of
hardcoding them (see comments in each file for defaults): `KIDS_BASE_PATH`,
`KIDS_DATA_DIR`, `KIDS_ASTRONOMALY_OUTPUT_DIR`, `DR4_BATCHES_DIR`,
`TEGLIE_SCRIPTS_DIR`, `ZOOBOT_DIR`, `ZOOBOT_CHECKPOINT`, `ML_SCORES_CSV`,
`UMAP_EMBEDDING_PATH`, `EXTERNAL_LENS_CSV`. `teglie_scripts`
([TEGLIE](https://github.com/margres/TEGLIE)) and
[`zoobot`](https://github.com/mwalmsley/zoobot) are external dependencies
referenced by a few files but not included in this repo.
