"""
Similarity search in feature space (paper Sec. "Similarity search").

For each grade A/B candidate identified during the active-learning stage,
retrieves its 512 nearest neighbours (k-NN, Euclidean distance) among the PCA
feature vectors of the full sample, and writes them to a JSON file keyed by
query ID. These neighbourhoods are what the interactive grading interface
(`interactive_umap_panel.py`) displays for expert re-inspection.

Extracted from the original analysis notebook (DR4_NN_human_label_5.ipynb);
the calls in `if __name__ == "__main__"` below reproduce the three neighbour
files actually used in this work (neighbors_A.json, neighbors_B_C.json,
neighbors_AB_distances.json).
"""
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def _atomic_json_dump(obj, path, indent=2):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def build_neighbors_json_for_queries(
    df_full,
    df_query,
    features,
    k_neighbors=500,
    neighbors_json_path="neighbors.json",
    metric="euclidean",
    overwrite=False,
    save_every=200,
    store_distances=False,
):
    """
    df_full : DataFrame with an "ID" column -- the full sample pool.
    df_query : DataFrame with an "ID" column -- the query objects (e.g. grade
        A/B candidates) to find neighbours for.
    features : DataFrame indexed by ID, with numeric feature columns named
        "0".."N" (the PCA-reduced BYOL embedding).
    Writes/resumes incrementally to `neighbors_json_path` every `save_every`
    queries, so an interrupted run can continue where it left off.
    """
    df_full = df_full.copy()
    df_query = df_query.copy()
    features = features.copy()

    df_full.columns = df_full.columns.str.strip()
    df_query.columns = df_query.columns.str.strip()
    features.columns = features.columns.map(lambda c: str(c).strip())

    df_full["ID"] = df_full["ID"].astype(str).str.strip()
    df_query["ID"] = df_query["ID"].astype(str).str.strip()

    # features index is the authoritative ID
    features.index = features.index.astype(str).str.strip()
    if "ID" in features.columns:
        features["ID"] = features["ID"].astype(str).str.strip()

    # Feature columns are named "0".."N" (PCA components)
    feat_cols = [c for c in features.columns if c != "ID"]
    feat_cols = [c for c in feat_cols if str(c).isdigit()]
    feat_cols = sorted(feat_cols, key=lambda x: int(x))
    if len(feat_cols) == 0:
        raise ValueError("No feature columns found (expected columns named 0..N).")

    query_ids = df_query["ID"].tolist()
    pool_ids = features.index.tolist()  # full pool = all feature vectors
    query_ids_present = [i for i in query_ids if i in features.index]

    missing_queries = sorted(set(query_ids) - set(query_ids_present))
    if missing_queries:
        print(f"[WARN] {len(missing_queries)} query IDs not in features.index. Skipping them.")
    if len(pool_ids) == 0:
        raise ValueError("No pool IDs exist in features.index. Cannot compute neighbors.")
    if len(query_ids_present) == 0:
        raise ValueError("No query IDs exist in features.index. Nothing to do.")

    pool_feat = features.loc[pool_ids, feat_cols]
    X_pool = pool_feat.to_numpy(dtype=np.float32)
    pool_ids_arr = pool_feat.index.to_numpy()

    n_neighbors_fit = min(k_neighbors + 1, len(pool_ids_arr))  # +1: query is its own nearest neighbour
    knn = NearestNeighbors(n_neighbors=n_neighbors_fit, metric=metric, algorithm="auto")
    knn.fit(X_pool)

    # Resume from an existing (possibly partial) run
    neighbors_dict = {}
    if (not overwrite) and os.path.exists(neighbors_json_path):
        try:
            with open(neighbors_json_path, "r") as f:
                raw = json.load(f)
            raw = {str(k).strip(): v for k, v in raw.items()}
            for qid, v in raw.items():
                if isinstance(v, dict) and "neighbors" in v:
                    neighbors_dict[qid] = [str(x).strip() for x in v.get("neighbors", [])]
                elif isinstance(v, list):
                    neighbors_dict[qid] = [str(x).strip() for x in v]
            print(f"[INFO] Loaded {len(neighbors_dict)} queries from {neighbors_json_path}")
        except Exception as e:
            print(f"[WARN] Failed to load existing {neighbors_json_path} -- starting fresh. ({e})")
            neighbors_dict = {}

    processed = 0
    for qid in query_ids_present:
        qid = str(qid).strip()
        if (not overwrite) and (qid in neighbors_dict):
            continue

        q_vec = features.loc[qid, feat_cols].to_numpy(dtype=np.float32)[None, :]
        dists, idx = knn.kneighbors(q_vec, n_neighbors=n_neighbors_fit)
        dists, idx = dists[0].tolist(), idx[0].tolist()

        neighbor_ids, neighbor_dists = [], []
        for dist, j in zip(dists, idx):
            nid = str(pool_ids_arr[j]).strip()
            if nid == qid:
                continue
            neighbor_ids.append(nid)
            if store_distances:
                neighbor_dists.append(float(dist))
            if len(neighbor_ids) >= k_neighbors:
                break

        neighbors_dict[qid] = (
            {"neighbors": neighbor_ids, "distances": neighbor_dists} if store_distances else neighbor_ids
        )

        processed += 1
        if processed % save_every == 0:
            gc.collect()
            _atomic_json_dump(neighbors_dict, neighbors_json_path, indent=2)

    _atomic_json_dump(neighbors_dict, neighbors_json_path, indent=2)
    return neighbors_dict


if __name__ == "__main__":
    # df: expert-graded candidates (columns "ID", "origin", "final_grade")
    # df_full: the full sample, with an "ID" column
    # features: the full ~3.7M-galaxy PCA-reduced BYOL feature space, indexed
    #   by ID, columns "0".."23" -- NOT included in data/ (it's ~420MB
    #   compressed; see README). Point this at your own copy to run this.
    df = pd.read_csv("data/expert_grades.csv")
    df_full = pd.read_parquet("data/umap_embedding.parquet")
    features = pd.read_parquet("path/to/PCA_Decomposer_output.parquet")

    df_grade_a = df[(df["origin"].str.contains("AL", na=False)) & (df["final_grade"] == "A")].reset_index(drop=True)
    build_neighbors_json_for_queries(
        df_full=df_full, df_query=df_grade_a, features=features,
        k_neighbors=512, neighbors_json_path="neighbors_A.json", save_every=100,
    )

    df_grade_bc = df[(df["origin"].str.contains("AL", na=False)) & (df["final_grade"].isin(["B", "C"]))].reset_index(drop=True)
    build_neighbors_json_for_queries(
        df_full=df_full, df_query=df_grade_bc, features=features,
        k_neighbors=512, neighbors_json_path="neighbors_B_C.json", save_every=100,
    )

    df_grade_ab = df[(df["origin"].str.contains("AL", na=False)) & (df["final_grade"].isin(["A", "B"]))].reset_index(drop=True)
    build_neighbors_json_for_queries(
        df_full=df_full, df_query=df_grade_ab, features=features,
        k_neighbors=512, neighbors_json_path="neighbors_AB_distances.json",
        save_every=100, store_distances=True,
    )
