"""
UMAP projection of the full feature space (paper Fig. "umap_with_arrows"):
the ~3.7M-galaxy embedding coloured by trained score, with known and newly
found A/B lens candidates overlaid.

Extracted from the original results notebook (Plots_interpretation_grades_experts.ipynb);
the exploratory/plotting cells around it (candidate tables, mosaics,
probability-density figure) are not reproduced here -- see that notebook for
those. Data needed to run this script is in `data/`:

  - umap_embedding.parquet -- ID, UMAP1, UMAP2, trained_score, human_label
    for the full DR4 bright-galaxy sample (trimmed/downcast from the
    original df_matched_umap.parquet for size).
  - pca_features.parquet -- the PCA-reduced BYOL feature space, used only to
    reproduce the 10 initial AL seed points (evenly spaced along the first
    principal component).
  - expert_grades.csv -- ID, final_grade, origin_upd for expert-graded
    candidates (from Astronomaly:Protege active learning; "origin_upd"
    encodes whether an ID was already known from prior searches, e.g.
    TEGLIE/LINKS).

Not reproduced here: the "9 farthest known lenses" annotation arrows, which
require the auxiliary NN-distance analysis described in the Results section
-- this script plots the base figure without those annotations
(`df_far_umap=None`).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

KNOWN_TAGS = ("TEGLIE_1", "TEGLIE_2", "LINKS")


def number_to_letters(n):
    """1 -> 'A', 2 -> 'B', ..., 27 -> 'AA', ... (used to label df_far_umap rows)."""
    result = ""
    while n > 0:
        n, remainder = divmod(n - 1, 26)
        result = chr(65 + remainder) + result
    return result


def plot_umap_colored_with_overlays(
    df, selected_inds, cmap="BuPu", outfile=None, df_far_umap=None,
):
    """
    df : DataFrame with columns ID, UMAP1, UMAP2, trained_score, human_label,
        final_grade, origin_upd, in_previous_searches (bool).
    selected_inds : IDs of the 10 initial AL seed points (gold stars).
    df_far_umap : optional DataFrame of the "farthest known lenses" to
        annotate with numbered arrows (see module docstring).
    """
    df_not_found = df[df["human_label"] == -1].sort_values(by="trained_score", ascending=True).reset_index(drop=True)
    d = df_not_found[["UMAP1", "UMAP2", "trained_score", "ID"]]
    if len(d) == 0:
        raise ValueError("No rows to plot after filtering.")

    df_found = df[(~df["in_previous_searches"]) & (df["origin_upd"].str.contains(r"\bAL\b", na=False))]
    df_5, df_4 = df_found[df_found["final_grade"] == "A"], df_found[df_found["final_grade"] == "B"]

    df_known = df[df["in_previous_searches"] & (df["human_label"] != -1)]
    df_known_5, df_known_4 = df_known[df_known["final_grade"] == "A"], df_known[df_known["final_grade"] == "B"]

    df_known_not_found = df[df["in_previous_searches"] & (df["human_label"] == -1)]
    df_known_5_nf = df_known_not_found[df_known_not_found["final_grade"] == "A"]
    df_known_4_nf = df_known_not_found[df_known_not_found["final_grade"] == "B"]

    norm = Normalize(vmin=float(d["trained_score"].min()), vmax=float(d["trained_score"].max()))
    fig, ax = plt.subplots(figsize=(14, 12))

    sc = ax.scatter(d["UMAP1"], d["UMAP2"], c=d["trained_score"], cmap=cmap, norm=norm,
                     s=3, alpha=1, rasterized=True, linewidths=0.2)

    ax.scatter(df_known_4_nf["UMAP1"], df_known_4_nf["UMAP2"], c="cyan", edgecolors="k",
               linewidths=0.6, s=20, alpha=1, label="B known", rasterized=True)
    ax.scatter(df_known_5_nf["UMAP1"], df_known_5_nf["UMAP2"], c="#FFFF2E", edgecolors="k",
               linewidths=0.6, s=20, alpha=1, label="A known", rasterized=True)
    ax.scatter(df_4["UMAP1"], df_4["UMAP2"], c="white", edgecolors="red",
               linewidths=1, s=20, alpha=1, label="B this work", rasterized=True)
    ax.scatter(df_5["UMAP1"], df_5["UMAP2"], c="red", edgecolors="red",
               linewidths=0.8, s=20, alpha=1, label="A this work", rasterized=True)
    ax.scatter(df_known_4["UMAP1"], df_known_4["UMAP2"], c="white", edgecolors="k",
               linewidths=1.5, s=30, alpha=1, label="B re-discovery", rasterized=True)
    ax.scatter(df_known_5["UMAP1"], df_known_5["UMAP2"], c="red", edgecolors="k",
               linewidths=1.5, s=30, alpha=1, label="A re-discovery", rasterized=True)

    df_initial = df[df["ID"].astype(str).isin(selected_inds)]
    ax.scatter(df_initial["UMAP1"], df_initial["UMAP2"], marker="*", s=30, c="k",
               edgecolors="k", linewidths=0.5, label="Initial AL seeds", zorder=5)

    if df_far_umap is not None:
        placed = []

        def too_close(x, y, placed, min_sep=0.6):
            return any((x - px) ** 2 + (y - py) ** 2 < min_sep ** 2 for px, py in placed)

        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for i, row in enumerate(df_far_umap.itertuples(), start=1):
            x, y = row.UMAP1, row.UMAP2
            r, theta = 0.4, 0.05
            x_text, y_text = x, y
            for _ in range(60):
                x_text = np.clip(x + r * np.cos(theta) + 0.3, xlim[0] + 0.3, xlim[1] - 0.3)
                y_text = np.clip(y + r * np.sin(theta) + 0.35, ylim[0] + 0.3, ylim[1] - 0.3)
                if not too_close(x_text, y_text, placed, min_sep=0.7):
                    break
                theta += np.pi / 6
                r += 0.05
            placed.append((x_text, y_text))
            ax.annotate(number_to_letters(i), xy=(x, y), xytext=(x_text, y_text),
                        fontsize=13, weight="bold", color="black", ha="center", va="center",
                        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1),
                        arrowprops=dict(arrowstyle="-", lw=1.2, color="black"), zorder=10)

    desired_order = ["A this work", "B this work", "A re-discovery", "B re-discovery",
                      "A known", "B known", "Initial AL seeds"]
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("Trained Score", fontsize=14)
    cbar.ax.tick_params(labelsize=14)
    ax.set_xlabel("UMAP 1", fontsize=14)
    ax.set_ylabel("UMAP 2", fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.set_xlim(df["UMAP1"].min() - 0.15, df["UMAP1"].max() + 0.15)
    ax.set_ylim(df["UMAP2"].min() - 0.15, df["UMAP2"].max() + 0.15)

    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    ordered = [(label_to_handle[l], l) for l in desired_order if l in label_to_handle]
    ax.legend([h for h, _ in ordered], [l for _, l in ordered], loc="best", frameon=True, fontsize=13)

    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    umap_df = pd.read_parquet("data/umap_embedding.parquet")
    grades = pd.read_csv("data/expert_grades.csv")

    grades["ID"] = grades["ID"].astype(str).str.strip()
    umap_df["ID"] = umap_df["ID"].astype(str).str.strip()
    df = umap_df.merge(grades[["ID", "final_grade", "origin_upd"]], on="ID", how="left")
    df["origin_upd"] = df["origin_upd"].fillna("")
    df["in_previous_searches"] = df["origin_upd"].str.contains("|".join(KNOWN_TAGS), na=False)

    # The 10 initial AL seeds: evenly spaced along the first component of the
    # full ~3.7M-galaxy PCA feature space (that file is ~420MB and not
    # included here; these IDs are its deterministic result, confirmed
    # present in umap_embedding.parquet).
    selected_inds = [
        "KiDSDR4 J231038.033-331053.44", "KiDSDR4 J032731.259-282734.88",
        "KiDSDR4 J112606.681-002712.26", "KiDSDR4 J230154.051-304255.93",
        "KiDSDR4 J010651.081-331336.28", "KiDSDR4 J084530.504-011445.41",
        "KiDSDR4 J003621.624-302236.42", "KiDSDR4 J021226.879-333110.18",
        "KiDSDR4 J002514.555-315235.56", "KiDSDR4 J005945.108-311710.21",
    ]

    plot_umap_colored_with_overlays(df, selected_inds, outfile="umap_with_arrows.png")
