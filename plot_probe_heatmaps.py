#!/usr/bin/env python3
import os
import json
import argparse
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer


def parse_summary_json(path: str) -> Dict[str, Any]:
    """Parse a summary JSON, returning a flat dict with metrics for probe, pair_probe, and baseline.

    Keys emitted include:
      - layer, position_offset
      - accuracy, balanced_accuracy, roc_auc (probe)
      - pair_accuracy, pair_balanced_accuracy, pair_roc_auc (if present)
      - base_accuracy_at_0, base_balanced_accuracy_at_0, base_roc_auc (baseline)
    """
    with open(path, "r") as f:
        data = json.load(f)

    out: Dict[str, Any] = {}
    out["layer"] = int(data.get("layer"))
    pos = data.get("position_offset", np.nan)
    if pos is not np.nan:
        pos = int(pos)
    out["position_offset"] = pos

    probe = data.get("probe", {})
    out["accuracy"] = float(probe.get("accuracy", np.nan))
    out["balanced_accuracy"] = float(probe.get("balanced_accuracy", np.nan))
    out["roc_auc"] = float(probe.get("roc_auc", np.nan))

    pair = data.get("pair_probe", None)
    if isinstance(pair, dict):
        out["pair_accuracy"] = float(pair.get("accuracy", np.nan))
        out["pair_balanced_accuracy"] = float(pair.get("balanced_accuracy", np.nan))
        out["pair_roc_auc"] = float(pair.get("roc_auc", np.nan))

    base = data.get("baseline_disc_logodds", {})
    out["base_accuracy_at_0"] = float(base.get("accuracy_at_0", np.nan))
    out["base_balanced_accuracy_at_0"] = float(base.get("balanced_accuracy_at_0", np.nan))
    out["base_roc_auc"] = float(base.get("roc_auc", np.nan))

    return out


def collect_metrics(input_dir: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for fname in os.listdir(input_dir):
        if not fname.endswith(".json"):
            continue
        if not fname.startswith("summary_"):
            continue
        path = os.path.join(input_dir, fname)
        try:
            rec = parse_summary_json(path)
        except Exception:
            continue
        rec["path"] = path
        rows.append(rec)

    if not rows:
        raise RuntimeError(f"No summary_*.json files found in {input_dir}")
    df = pd.DataFrame(rows)
    return df


def _token_label_for_offsets(model_id: str, positions_sorted: List[int],
                             word: str = "corgis", hypernym: str = "dogs",
                             prefix_newlines: int = 2) -> List[str]:
    tok = AutoTokenizer.from_pretrained(model_id)
    nl = "\n" * prefix_newlines
    prompt = f"{nl}Do you think {word} are a {hypernym}? Answer:"
    ids = tok(prompt, add_special_tokens=False)["input_ids"]

    labels: List[str] = []
    for off in positions_sorted:
        idx = len(ids) + off if off < 0 else off
        idx = max(0, min(len(ids) - 1, idx))
        tid = ids[idx]
        piece = tok.decode([tid])
        # Mask nouns
        if word in piece:
            piece = piece.replace(word, "noun1")
        if hypernym in piece:
            piece = piece.replace(hypernym, "noun2")
        # Trim spaces around for cleaner labels
        labels.append(piece.strip())
    return labels


def plot_heatmap(df: pd.DataFrame, value_col: str, output_path: str, title: str, 
                 model_id: str = "google/gemma-2-2b",
                 word: str = "corgis",
                 hypernym: str = "dogs") -> None:
    # Filter to rows with a valid position_offset
    d = df.copy()
    d = d[~d["position_offset"].isna()].copy()

    # Create pivot: rows=layer, cols=position_offset
    # Ensure layers are sorted ascending, then invert y-axis so largest on top
    layers_sorted = sorted(d["layer"].dropna().unique().tolist())
    positions_sorted = sorted([int(x) for x in d["position_offset"].dropna().unique().tolist()])

    piv = d.pivot_table(index="layer", columns="position_offset", values=value_col, aggfunc="mean")
    # Reindex to full grid in case of missing entries
    piv = piv.reindex(index=layers_sorted, columns=positions_sorted)

    plt.figure(figsize=(max(6, len(positions_sorted) * 0.6), max(4, len(layers_sorted) * 0.4)))
    # Build annotation strings with two decimals and no leading zero for values in [0,1)
    def fmt_val(v):
        if pd.isna(v):
            return ""
        s = f"{v:.2f}"
        # Remove leading zero for 0.x values
        if v >= 0 and v < 1:
            if s.startswith("0"):
                s = s[1:]
        return s
    annot_df = piv.applymap(fmt_val)

    ax = sns.heatmap(
        piv,
        annot=annot_df,
        fmt="",
        cmap="viridis",
        cbar_kws={"label": value_col},
        linewidths=0.5,
        linecolor="white",
    )
    ax.set_title(title)
    # Compute x tick labels from tokenizer pieces at those offsets
    xticklabels = _token_label_for_offsets(model_id, positions_sorted, word=word, hypernym=hypernym)
    ax.set_xlabel("token (from end)")
    ax.set_ylabel("layer")
    ax.set_xticklabels(xticklabels, rotation=45, ha="right")
    # Put highest layer on top
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Plot probe heatmaps over layers and position offsets")
    ap.add_argument("--input_dir", type=str, default="/datastor1/jdr/gv-gap/gv-mechinterp/probe_results")
    ap.add_argument("--output_prefix", type=str, default="probe_heatmap")
    ap.add_argument("--model_id", type=str, default="google/gemma-2-2b")
    ap.add_argument("--example_word", type=str, default="corgis")
    ap.add_argument("--example_hypernym", type=str, default="dogs")
    args = ap.parse_args()

    df = collect_metrics(args.input_dir)

    # Metrics to render if present
    metric_specs = [
        ("accuracy", "Probe Accuracy by Layer and Position Offset", "accuracy"),
        ("balanced_accuracy", "Probe Balanced Accuracy by Layer and Position Offset", "balanced_accuracy"),
        ("roc_auc", "Probe ROC-AUC by Layer and Position Offset", "roc_auc"),
        ("pair_accuracy", "Pair-Probe Accuracy by Layer and Position Offset", "pair_accuracy"),
        ("pair_balanced_accuracy", "Pair-Probe Balanced Accuracy by Layer and Position Offset", "pair_balanced_accuracy"),
        ("pair_roc_auc", "Pair-Probe ROC-AUC by Layer and Position Offset", "pair_roc_auc"),
    ]

    for col, title, suffix in metric_specs:
        if col in df.columns and df[col].notna().any():
            out_path = os.path.join(args.input_dir, f"{args.output_prefix}_{suffix}.png")
            plot_heatmap(df, col, out_path, title, model_id=args.model_id, word=args.example_word, hypernym=args.example_hypernym)
            print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

