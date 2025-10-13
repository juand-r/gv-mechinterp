import argparse
import math
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


def best_threshold_accuracy(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Sweep thresholds over unique scores to maximize accuracy.

    Returns (best_acc, best_thresh).
    """
    if len(scores) == 0:
        return float("nan"), float("nan")
    # Sort unique thresholds
    thr = np.unique(scores)
    best_acc = -1.0
    best_t = 0.0
    for t in thr:
        preds = (scores > t).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_t = t
    return float(best_acc), float(best_t)


def add_legend_metrics(ax, df: pd.DataFrame):
    # Define ground-truth label from taxo: yes->1, no->0
    y = (df["taxo"].astype(str).str.lower() == "yes").astype(int).values

    vx = df["g_logodds_noun2"].values.astype(float)
    vy = df["v_logodds_yes"].values.astype(float)

    # Pearson overall
    corr_all_gv = pearsonr(vx, vy)[0] if len(vx) > 1 else float("nan")

    # Pearson per class
    mask_pos = y == 1
    mask_neg = y == 0
    corr_pos = pearsonr(vx[mask_pos], vy[mask_pos])[0] if mask_pos.sum() > 1 else float("nan")
    corr_neg = pearsonr(vx[mask_neg], vy[mask_neg])[0] if mask_neg.sum() > 1 else float("nan")

    # Best threshold accuracies
    acc_g_best, thr_g = best_threshold_accuracy(vx, y)
    acc_v_best, thr_v = best_threshold_accuracy(vy, y)

    txt = (
        f"pearson(all)={corr_all_gv:.3f}\n"
        f"pearson(pos)={corr_pos:.3f}, pearson(neg)={corr_neg:.3f}\n"
        f"best-acc: gen={acc_g_best:.3f} @ {thr_g:.3f}, val={acc_v_best:.3f} @ {thr_v:.3f}"
    )
    ax.legend([txt], loc="best", frameon=True)


def plot_scatter(df: pd.DataFrame, title: str, out_png: str):
    x = df["g_logodds_noun2"].values.astype(float)
    y = df["v_logodds_yes"].values.astype(float)

    fig, ax = plt.subplots(figsize=(6, 5))
    # Color by class: positive (taxo == yes) in red, negative (taxo == no) in blue
    labels_bin = (df["taxo"].astype(str).str.lower() == "yes").astype(int).values
    mask_pos = labels_bin == 1
    mask_neg = labels_bin == 0
    ax.scatter(x[mask_neg], y[mask_neg], s=10, alpha=0.6, c="blue")
    ax.scatter(x[mask_pos], y[mask_pos], s=10, alpha=0.6, c="red")
    ax.set_xlabel("Generator log-odds(noun2)")
    ax.set_ylabel("Validator log-odds(Yes)")
    ax.set_title(title)
    add_legend_metrics(ax, df)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_csv", type=str, required=True)
    ap.add_argument("--ra_csv", type=str, required=False)
    ap.add_argument("--out_base_png", type=str, default="scatter_base.png")
    ap.add_argument("--out_ra_png", type=str, default="scatter_rankaligned.png")
    return ap.parse_args()


def main():
    args = parse_args()
    base_df = pd.read_csv(args.base_csv)
    plot_scatter(base_df, title="Base: G vs V log-odds", out_png=args.out_base_png)
    if args.ra_csv:
        ra_df = pd.read_csv(args.ra_csv)
        plot_scatter(ra_df, title="RankAligned: G vs V log-odds", out_png=args.out_ra_png)


if __name__ == "__main__":
    main()

