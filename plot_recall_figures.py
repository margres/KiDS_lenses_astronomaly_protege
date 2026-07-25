"""
AL hyperparameter evaluation figures (paper Sec. "Evaluation set"):
Fig. recall_side_by_side (number of recovered SGLs vs. rank, for the
original and re-inspected G+24 labels) and Fig. tau_plot (recovery at a
fixed budget of 2,000 labelled objects, as a function of the exploration
parameter tau).

Extracted from the original analysis notebook (Recalls_51k_automatic.ipynb),
keeping only the recall-calculation and plotting code actually used for the
paper figures; the many exploratory redefinitions/dead variants in that
notebook are not reproduced here.

Each hyperparameter run (one AL configuration: dataset, tradeoff tau,
batch size, scoring strategy) lives in its own output folder named
"<dataset>_dimred_<method>_var_<var>_prepbefore_<prep>_<gp_method>_tradeoff_<tau>_batches_<batch>_score_<score>",
produced by astronomaly/scripts/dr4_all.py or astronomaly_scripted.py.
`create_recall_files` reads each folder's `ml_scores_<n>*.csv` (AL/acquisition
scores merged with ground-truth labels) and writes `<recalls_filename>_<n>.npz`
(rank, recall, and true-positive-count arrays) into that same folder; the
plotting functions then read those .npz files back across many folders at once.
"""
import glob
import itertools
import logging
import os
from collections import defaultdict
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle  # noqa: F401 (kept for parity with original)
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import re

logging.basicConfig(level=logging.INFO)

FOLDER_PATTERN = (
    r'([^_]+)_dimred_([^_]+)_var_([^_]+)_prepbefore_([^_]+)_([^_]+)'
    r'_tradeoff_([^_]+)_batches_([^_]+)_score_([^_]+)'
)


def extract_variables(folder_name: str, pattern: str = FOLDER_PATTERN) -> Tuple[str, ...]:
    match = re.search(pattern, folder_name)
    if not match:
        raise ValueError("Folder name does not match the expected pattern")
    return match.groups()


# --------------------------------------------------------------------------
# Recall calculation -- computes and caches per-run recall/TP-vs-rank arrays
# --------------------------------------------------------------------------

def to_interest_score(df, column_name='LABEL'):
    df[column_name] = df[column_name].replace({1: 5, 2: 5})
    return df


def add_labels(df_score, df_labels):
    """Merge one run's AL/anomaly scores with the ground-truth labels."""
    merged_df = pd.merge(df_score, df_labels[['KIDS_ID', 'LABEL']], on='KIDS_ID', how='left')
    if 5 not in merged_df['LABEL'].values:
        merged_df = to_interest_score(merged_df)
    return merged_df


def read_scores(folder: str, n_labelled: int, df_labels: pd.DataFrame) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(folder, f'ml_scores_{n_labelled}*.csv'))
    if not csv_files:
        raise ValueError(f"No matching files found in folder: {folder}")
    selected_file = next((f for f in csv_files if 'b' in os.path.basename(f).split('.csv')[0]), csv_files[0])
    df_score = pd.read_csv(selected_file)
    rename_columns = {'Unnamed: 0': 'KIDS_ID', 'Index': 'KIDS_ID'}
    df_score.rename(columns=lambda col: rename_columns.get(col, col), inplace=True)
    return add_labels(df_score, df_labels)


def recall(ml_score: pd.DataFrame, n_bin: int = 100, column: str = 'LABEL',
           sort_by: str = 'trained_score') -> Tuple[np.ndarray, List[float], List[int]]:
    """Recall (and true-positive count) vs. rank, counting grade >= 3 as a true SGL."""
    df_sorted = ml_score.sort_values(sort_by, ascending=False)
    num_elements = np.arange(1, len(df_sorted) + 1, n_bin)
    recalls, TP_list = [], []
    for i in num_elements:
        true_labels = df_sorted.iloc[:i][column]
        TP = (true_labels >= 3).sum()
        FN = (df_sorted.iloc[i:][column] >= 3).sum()
        recalls.append(TP / (TP + FN))
        TP_list.append(TP)
    return num_elements, recalls, TP_list


def recall_HQ(ml_score: pd.DataFrame, n_bin: int = 100, column: str = 'LABEL',
              sort_by: str = 'trained_score') -> Tuple[np.ndarray, List[float], List[int]]:
    """As `recall`, but for high-quality candidates only (grade >= 4)."""
    df_sorted = ml_score.sort_values(sort_by, ascending=False)
    num_elements = np.arange(1, len(df_sorted) + 1, n_bin)
    recalls, TP_list = [], []
    for i in num_elements:
        true_labels = df_sorted.iloc[:i][column]
        TP = (true_labels >= 4).sum()
        FN = (df_sorted.iloc[i:][column] >= 4).sum()
        recalls.append(TP / (TP + FN))
        TP_list.append(TP)
    return num_elements, recalls, TP_list


def create_recall_files(folder_list, n_labelled_list, df_labels, recalls_filename,
                         overwrite=True, sort_by='trained_score', HQ=True):
    """Compute and cache recall/TP arrays as <recalls_filename>_<n>.npz in each run folder."""
    for folder in folder_list:
        try:
            extract_variables(folder)
        except ValueError as e:
            logging.error(f"Error processing folder {folder}: {e}")
            continue
        for n in n_labelled_list:
            npz_file_path = os.path.join(folder, f'{recalls_filename}_{n}.npz')
            if os.path.exists(npz_file_path) and not overwrite:
                logging.info(f"{npz_file_path} already exists. Skipping...")
                continue
            try:
                df_score = read_scores(folder, n, df_labels)
                if HQ:
                    num_elements, recalls, TP = recall_HQ(df_score, sort_by=sort_by)
                else:
                    num_elements, recalls, TP = recall(df_score, sort_by=sort_by)
                np.savez(npz_file_path, num_elements=num_elements, recalls=recalls, TP=TP)
            except Exception as e:
                logging.error(f"Error processing file for n={n} in folder {folder}: {e}")


# --------------------------------------------------------------------------
# Plotting -- Fig. recall_side_by_side
# --------------------------------------------------------------------------

def plot_from_different_folders_fixed_n(
    folder_list, n_labelled_list, recalls_filename='', y_axis='recalls',
    plot_name='recall', plot_title='', split_name='65x65BG_newlytrained',
    add_info_fodler=False, ylim_zoom=50, y_label='Number of Lenses', figsize=(9, 10),
):
    """One curve per AL run (colour = batch size, line style = trained/acquisition/bootstrap)."""
    plt.figure(figsize=figsize)
    plt.rc('font', family='Nimbus Roman')

    folder_list = sorted(folder_list, key=lambda f: ("known" in f, "_score_acquisition" in f))

    ax = plt.gca()
    axins = inset_axes(ax, width="44%", height="44%", loc='lower right', borderpad=4)

    trained_linestyle = "-"
    acq_linestyle = (0, (4, 4))
    known_linestyle = (0, (1, 3))
    color_palette = sns.color_palette("tab20", 12)
    run2color = {}
    color_idx = 0
    num_elements, recalls = np.array([]), np.array([])

    for folder in folder_list:
        for n in n_labelled_list:
            try:
                data = np.load(os.path.join(folder, f'{recalls_filename}{n}.npz'))
                ei = extract_variables(folder)[5]
                ei = ei if ei != 'None' else ''
                batch = extract_variables(folder)[6]
                split_var = extract_variables(folder)[0].split("/")[-1].split(split_name)[-1] if add_info_fodler else ''
                label = fr'{split_var} $\tau$={ei}, ' if ei != '' else f'{split_var}'
                label += f'batch={batch}'

                num_elements = data['num_elements']
                recalls = data[y_axis]

                is_known = "known" in folder
                is_trained = extract_variables(folder)[7] == "score"
                run_key = folder.replace("_score_score", "").replace("_score_acquisition", "")

                if is_known:
                    color, line_style = "red", known_linestyle
                else:
                    if run_key not in run2color:
                        run2color[run_key] = color_palette[color_idx % len(color_palette)]
                        color_idx += 1
                    color = run2color[run_key]
                    line_style = trained_linestyle if is_trained else acq_linestyle

                ax.plot(num_elements, recalls, label=label, color=color, linestyle=line_style)
                axins.plot(num_elements, recalls, label=label, color=color, linestyle=line_style)
            except FileNotFoundError:
                print(f'File {recalls_filename}{n}.npz not found for {folder} and n={n}. Skipping...')
                continue

    # Reference curves: random ordering and Isolation Forest, from a no-AL baseline run
    baseline_folder = 'notraining_bestseed4_65x65BG_protege_dimred_pca_var_0.99_prepbefore_sigmaclipgray_GP_tradeoff_None_batches_0_score_score'
    try:
        data = np.load(os.path.join(baseline_folder, f'{recalls_filename}10.npz'))
        ax.plot(data['num_elements'], data[y_axis], label='random', lw=0.5, color='k', linestyle='-')
        axins.plot(data['num_elements'], data[y_axis], label='random', color='k', lw=0.5, linestyle='-')

        data = np.load(os.path.join(baseline_folder, f'{recalls_filename}50.npz'))
        ax.plot(data['num_elements'], data[y_axis], label='IF', color='brown', linestyle='-.')
        axins.plot(data['num_elements'], data[y_axis], label='IF', color='brown', linestyle='-.')
    except FileNotFoundError:
        print(f"Baseline (random/IF) files not found in {baseline_folder}; skipping those reference curves.")

    style_handles = [
        Line2D([0], [0], color="black", linestyle=acq_linestyle, linewidth=2, label="Acquisition score"),
        Line2D([0], [0], color="black", linestyle=trained_linestyle, linewidth=2, label="Trained score"),
        Line2D([0], [0], color="black", linestyle=known_linestyle, linewidth=2, label="Bootstrap 10 SLs"),
    ]
    style_legend = ax.legend(handles=style_handles, frameon=False, fontsize=11, handlelength=2.5, bbox_to_anchor=(0.45, 1))
    ax.add_artist(style_legend)

    ax.set_xlabel('Index in ranked list', fontsize=16)
    ax.set_ylabel(y_label, fontsize=16)
    if len(num_elements):
        ax.set_xlim(-200, max(num_elements) + 5)
        ax.set_ylim(-0.5, max(recalls) + 2)
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title(plot_title, fontsize=13)

    axins.set_xlim(0, 5000)
    axins.set_ylim(0, ylim_zoom)
    axins.set_title("Zoom-in", fontsize=12)
    ax.tick_params(axis='both', labelsize=14)
    axins.tick_params(axis='both', labelsize=14)

    plt.tight_layout()
    plt.tight_layout(rect=[0, 0.1, 1, 1])
    os.makedirs('Recall_plots', exist_ok=True)
    plt.savefig(f'Recall_plots/{plot_name}_n_labelled_{n_labelled_list}.png', dpi=150, bbox_inches='tight')
    plt.close()


# --------------------------------------------------------------------------
# Plotting -- Fig. tau_plot
# --------------------------------------------------------------------------

def _to_float_or_none(value):
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _value_at_rank(num_elements, values, target_rank):
    num_elements, values = np.asarray(num_elements), np.asarray(values)
    idx = np.where(num_elements == target_rank)[0]
    if len(idx):
        return values[idx[0]]
    idx = np.where(num_elements >= target_rank)[0]
    if len(idx):
        return values[idx[0]]
    return values[-1]


def plot_parameter_scan_fixed_n(
    folder_list, n_labelled_list, scan_param_idx=5, scan_param_label=r'$\tau$',
    group_param_idx=6, group_param_label='batch', fixed_rank=2000,
    recalls_filename='HQ_recall_', y_axis='TP', plot_name='parameter_scan_fixed_n',
    plot_title='', split_name='65x65BG_newlytrained', add_info_fodler=False,
    y_label='% of lenses found', figsize=(9, 6),
):
    """Recovery at a fixed rank budget, as a function of tau (scan_param_idx) grouped by batch size."""
    plt.figure(figsize=figsize)
    plt.rc('font', family='Nimbus Roman')
    ax = plt.gca()

    trained_linestyle, acq_linestyle, known_linestyle = "-", (0, (4, 4)), (0, (1, 3))
    tab20 = sns.color_palette("tab20", 20)
    color_palette = [tab20[0], tab20[1], tab20[2]] + tab20[3:]
    batch2color, color_idx = {}, 0

    batch_curves = defaultdict(lambda: {"x": [], "y": []})
    trained_points, known_points = defaultdict(list), defaultdict(list)
    all_x = []

    for folder in folder_list:
        for n in n_labelled_list:
            try:
                data = np.load(os.path.join(folder, f'{recalls_filename}{n}.npz'))
                num_elements, tp = np.asarray(data["num_elements"]), np.asarray(data[y_axis])
                percent_found = _value_at_rank(num_elements, tp, fixed_rank)

                vars_ = extract_variables(folder)
                scan_value = _to_float_or_none(vars_[scan_param_idx])
                group_value = vars_[group_param_idx]
                is_known = "known" in folder
                is_trained = vars_[7] == "score"

                if group_value not in batch2color:
                    batch2color[group_value] = color_palette[color_idx % len(color_palette)]
                    color_idx += 1

                if scan_value is not None:
                    batch_curves[group_value]["x"].append(scan_value)
                    batch_curves[group_value]["y"].append(percent_found)
                    all_x.append(scan_value)
                elif is_known:
                    known_points[group_value].append(percent_found)
                elif is_trained:
                    trained_points[group_value].append(percent_found)
            except FileNotFoundError:
                print(f'File {recalls_filename}{n}.npz not found for {folder} and n={n}. Skipping...')
                continue

    for group_value, d in batch_curves.items():
        x, y = np.asarray(d["x"]), np.asarray(d["y"])
        if not len(x):
            continue
        order = np.argsort(x)
        ax.plot(x[order], y[order], marker='o', linestyle=acq_linestyle,
                color=batch2color[group_value], linewidth=1.8, alpha=0.8,
                label=f'{group_param_label}={group_value}')

    xmin, xmax = (min(all_x), max(all_x)) if all_x else (0, 1)
    for group_value, values in trained_points.items():
        if values:
            ax.hlines(float(np.mean(values)), xmin=xmin, xmax=xmax,
                      colors=batch2color.get(group_value, "k"), linestyles=trained_linestyle, linewidth=2)
    for group_value, values in known_points.items():
        if values:
            ax.hlines(float(np.mean(values)), xmin=xmin, xmax=xmax,
                      colors="red", linestyles=known_linestyle, linewidth=2)

    style_handles = [
        Line2D([0], [0], color="black", linestyle=acq_linestyle, linewidth=2, label="Acquisition score"),
        Line2D([0], [0], color="black", linestyle=trained_linestyle, linewidth=2, label="Trained score"),
        Line2D([0], [0], color="black", linestyle=known_linestyle, linewidth=2, label="Bootstrap 10 SLs"),
    ]
    style_legend = ax.legend(handles=style_handles, frameon=False, fontsize=13, handlelength=2.5, loc="upper left")
    ax.add_artist(style_legend)

    ax.set_xlabel(scan_param_label, fontsize=16)
    ax.set_ylabel(y_label, fontsize=16)
    ax.set_title(plot_title, fontsize=13)
    ax.tick_params(axis='both', labelsize=14)
    if all_x:
        ax.set_xlim(min(all_x) - 0.1, max(all_x) + 0.1)
    ax.legend(loc='best', fontsize=13, frameon=False)

    plt.tight_layout()
    os.makedirs('Recall_plots', exist_ok=True)
    n_tag = "_".join(map(str, n_labelled_list))
    plt.savefig(f'Recall_plots/{plot_name}_n_labelled_{n_tag}.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    # One folder per AL hyperparameter run (produced by dr4_all.py /
    # astronomaly_scripted.py); adjust this glob to wherever your runs live.
    folder_list = [f for f in glob.glob('24_*') + glob.glob('10*') if os.path.isdir(f)]
    folder_list = [f for f in folder_list if 'batches_1000' not in f]
    folder_list = [f for f in folder_list if 'batches_500' not in f]
    folder_list = [f for f in folder_list if 'batches_20' not in f]
    folder_list = [f for f in folder_list if 'batches_250' not in f]
    folder_list = [f for f in folder_list if 'batches_3000' not in f]
    folder_list = [f for f in folder_list if 'batches_4000' not in f]

    # Fig. recall_side_by_side, top panel: original G+24 labels as ground truth
    plot_from_different_folders_fixed_n(
        sorted(folder_list), [2001], plot_title='', y_axis='TP',
        recalls_filename='HQ_recall_', plot_name='paper_TEGLIE_labels',
        split_name='65x65BG_newlytrained',
        y_label='Number of Lenses (G+24 original grades)',
    )

    # Fig. recall_side_by_side, bottom panel: re-inspected G+24 grade A/B only
    plot_from_different_folders_fixed_n(
        sorted(folder_list), [2001], plot_title='', y_axis='TP',
        recalls_filename='HQ_recall_expgrade_', plot_name='paper_expert_labels',
        ylim_zoom=15, split_name='65x65BG_newlytrained',
        y_label='Number of A/B Lenses in G+24',
    )

    # Fig. tau_plot: recovery at rank 2000 vs. tau, original G+24 labels
    plot_parameter_scan_fixed_n(
        sorted(folder_list), [2001], scan_param_idx=5, scan_param_label=r'$\tau$',
        group_param_idx=6, group_param_label='batch', fixed_rank=2000,
        recalls_filename='HQ_recall_', y_axis='TP', plot_name='paper_tau_at_2000',
        plot_title='', split_name='65x65BG_newlytrained',
        y_label='Number of Lenses (G+24 original grades)',
    )
