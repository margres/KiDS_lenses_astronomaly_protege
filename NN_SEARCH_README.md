# Running the similarity search (paper Sec. "Similarity search")

End-to-end workflow for finding and inspecting the nearest neighbours of a
set of candidates in feature space: compute the neighbours, then click
through them to assign grades. Two files are involved, used in sequence.

## Step 1 -- compute the neighbours (`similarity_search.py`)

For each query candidate, finds its 512 nearest neighbours (k-NN, Euclidean
distance) among the full feature-space pool and writes them to a JSON file.

```python
from similarity_search import build_neighbors_json_for_queries

build_neighbors_json_for_queries(
    df_full=df_full,      # full sample pool: ID + PCA feature columns ("0".."N")
    df_query=df_query,    # the candidates you want neighbours for (e.g. grade A only)
    features=features,
    k_neighbors=512,
    neighbors_json_path="neighbors_A.json",
)
```

Run this once per confidence tier you want to expand (e.g. grade A, then
grade B+C) -- see the three example calls at the bottom of the script for
the exact tiers used in this work.

**Data needed:** the full ~3.7M-galaxy PCA feature space (`features`
above). This is *not* included in this repo -- it's ~420MB compressed, too
large to ship here. `data/umap_embedding.parquet` (which is included) is
only enough for `plot_umap.py`, not this step; point `features` at your own
copy of the full feature-space parquet to run this for real.

## Step 2 -- inspect and grade the neighbours

Pick one of two interchangeable tools; both read the same neighbours JSON.

### Option A: browser-based (`interactive_umap_panel.py`)

```
panel serve interactive_umap_panel.py --port 5006 \
    --allow-websocket-origin=localhost:5006
```

Open the URL it prints in a browser.

### Option B: desktop app (`knn_click_labeler.py`)

```
pip install pillow numpy
# Linux only, if tkinter isn't already installed:
#   sudo apt install python3-tk
python3 knn_click_labeler.py
```

Can also be packaged as a standalone app (no Python install needed to run
it): `pip install pyinstaller && pyinstaller --onedir --windowed --name
KNNSelector knn_click_labeler.py`, then copy `knn_cutouts/`,
`neighbors_*.json`, and `data/expert_grades.csv` into the resulting
`dist/KNNSelector/` folder next to the built executable.

### Both tools need, in the same directory as the script

- `neighbors_A.json` / `neighbors_B_C.json` -- from Step 1 (at least one
  must be present).
- `knn_cutouts/` -- a folder of `<ID>.png` cutouts, one per query and
  neighbour ID referenced in the JSON files. **Not included in this repo**
  -- these are the actual KiDS image cutouts; supply your own.
- `data/expert_grades.csv` -- already in this repo; used for query
  ordering and the per-object `final_grade`/`origin` metadata shown next to
  each tile.
- `selected_neighbors.csv`, `reviewed_queries.csv` -- progress/output
  files, created automatically on first save. Don't need to provide these.

### Grading

Click a tile once for grade A, twice for B, three times for C, a fourth
click clears it. "Done" (desktop app) marks the current query reviewed and
advances to the next. `Ctrl+S` saves, `Ctrl+Q` saves and quits, arrow keys
move between queries.
