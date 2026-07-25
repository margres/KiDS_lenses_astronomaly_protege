import os
import io
import numpy as np
import pandas as pd
import datashader as ds
import datashader.transfer_functions as tf
import holoviews as hv
import panel as pn
import matplotlib.pyplot as plt
from holoviews.operation.datashader import datashade, dynspread
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

hv.extension('bokeh')
pn.extension()

# ====================================================
# CONFIGURATION -- adjust these to your local data location, or set the
# matching env vars. DR4_BATCHES_DIR holds the batched DR4 cutouts plus
# id_index_map.npy (an ID -> (row, batch file) lookup). LENS_CSV2 is an
# optional external candidate list (from the FiLeK/TEGLIE project,
# https://github.com/margres/TEGLIE); leave unset to skip it.
# ====================================================
PREPROCESSED_DF = os.environ.get("UMAP_EMBEDDING_PATH", 'df_matched_umap.parquet')
DR4_BATCHES_DIR = os.environ.get("DR4_BATCHES_DIR", "dataset/dr4_batches")
ML_SCORES_CSV = os.environ.get("ML_SCORES_CSV", os.path.join("dataset", "ml_scores.csv"))
ID_INDEX_MAP = os.path.join(DR4_BATCHES_DIR, "id_index_map.npy")
LENS_CSV1 = 'lens_catalog.csv'
LENS_CSV2 = os.environ.get("EXTERNAL_LENS_CSV", "")

# ====================================================
# LOAD DATA
# ====================================================
print("Loading ID mapping...")
id_to_idx = np.load(ID_INDEX_MAP, allow_pickle=True).item()

def get_img_from_idx(idx):
    if idx not in id_to_idx:
        return None
    index, batch_file = id_to_idx[idx]
    batch_data = np.load(os.path.join(DR4_BATCHES_DIR, batch_file), mmap_mode='r')
    return batch_data[index]

print("Loading ML scores and UMAP embedding...")
df = pd.read_csv(ML_SCORES_CSV)
df_umap = pd.read_parquet(PREPROCESSED_DF)[['kids_id','UMAP1','UMAP2']]

# Determine ID column
if 'Unnamed: 0' in df.columns:
    id_col = 'Unnamed: 0'
elif 'Index' in df.columns:
    id_col = 'Index'
else:
    raise ValueError("No suitable ID column in df!")

df['kids_id'] = df[id_col].astype(str)
df_matched = df.merge(df_umap, on='kids_id', how='inner')
print(f"Matched DF shape: {df_matched.shape}")

# Load lenses (LENS_CSV2 is optional; skipped if EXTERNAL_LENS_CSV isn't set)
lens_dfs = [pd.read_csv(LENS_CSV1)]
if LENS_CSV2:
    lens_dfs.append(pd.read_csv(LENS_CSV2))
lens_ids_set = set(pd.concat(lens_dfs)['KIDS_ID'].astype(str).unique())
df_matched['is_lens'] = df_matched['kids_id'].astype(str).isin(lens_ids_set)
df_matched['is_highlight'] = df_matched['human_label'].isin([5])

# ====================================================
# CREATE HOLOVIEWS POINTS
# ====================================================
print("Creating Datashader plot...")

# All points (background)
hv_points = hv.Points(df_matched, kdims=['UMAP1','UMAP2'], vdims=['kids_id','trained_score','is_lens','is_highlight'])
shaded = datashade(hv_points, aggregator=ds.mean('trained_score'), cmap='BuPu', width=1200, height=1000)
shaded = dynspread(shaded, max_px=5)  # slightly enlarge points

# Grade 5 points (red)
grade5_points = hv.Points(
    df_matched[df_matched['is_highlight']].assign(category='Grade 5'),
    kdims=['UMAP1', 'UMAP2'],
    vdims=['category']
).opts(
    color='red', size=15, alpha=0.6, marker='circle'
)

# Known lenses (green)
lens_points = hv.Points(
    df_matched[df_matched['is_lens']].assign(category='Known Lens'),
    kdims=['UMAP1', 'UMAP2'],
    vdims=['category']
).opts(
    color='green', size=15, alpha=0.6, marker='diamond'
)


# Combine all layers
combined = shaded * grade5_points * lens_points


# ====================================================
# PANEL CALLBACKS
# ====================================================
img_pane = pn.pane.PNG(width=400, height=400)
info_pane = pn.pane.Markdown("**Click a point to view its image**")

def on_tap(x, y):
    if x is None or y is None:
        return
    # find nearest point
    row_idx = ((df_matched['UMAP1'] - x)**2 + (df_matched['UMAP2'] - y)**2).idxmin()
    row = df_matched.iloc[row_idx]
    kids_id = row['kids_id']
    cutout = get_img_from_idx(kids_id)
    if cutout is None:
        info_pane.object = f"Image for {kids_id} not found"
        img_pane.object = None
        return
    buf = io.BytesIO()
    plt.imsave(buf, cutout, cmap='gray')
    buf.seek(0)
    img_pane.object = buf
    info_pane.object = f"**ID:** {kids_id}\n\n**Trained score:** {row['trained_score']}"

# Link tap events
tap_stream = hv.streams.Tap(source=hv_points)
tap_stream.add_subscriber(lambda **kw: on_tap(kw.get('x'), kw.get('y')))

# ====================================================
# PANEL LAYOUT
# ====================================================
layout = pn.Row(
    pn.panel(
        combined.opts(
            active_tools=['wheel_zoom', 'box_zoom', 'pan']
        ),
        sizing_mode='stretch_both',
        width=1200, height=1000
    ),
    pn.Column(
        info_pane,
        img_pane,
        sizing_mode='fixed',
        width=700
    )
)

# ====================================================
# SERVE
# ====================================================
layout.servable()
print("Run with: panel serve interactive_umap_panel.py --show --allow-websocket-origin=127.0.0.1:5006")
