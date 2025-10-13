#!/usr/bin/env python3
import os
import json
import argparse
from typing import List, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def load_df(path: str) -> pd.DataFrame:
    with open(path, 'r') as f:
        recs = json.load(f)
    return pd.DataFrame(recs)


def format_annot(piv: pd.DataFrame) -> pd.DataFrame:
    def fmt(v):
        if pd.isna(v):
            return ""
        s = f"{v:.2f}"
        if 0 <= v < 1 and s.startswith('0'):
            s = s[1:]
        if -1 < v < 0 and s.startswith('-0'):
            s = '-' + s[2:]
        return s
    return piv.applymap(fmt)


def plot_heatmap_grid(df: pd.DataFrame, index: List[str], columns: List[str], value_col: str,
                      out_path: str, title: str, diverging: bool = False) -> bool:
    if value_col not in df.columns:
        return False
    d = df.copy()
    if not d[value_col].notna().any():
        return False
    piv = d.pivot_table(index=index[0], columns=columns[0], values=value_col, aggfunc='mean')
    # Order axes (prefer numeric ascending if possible)
    def sort_axis(values):
        vals = [v for v in values if pd.notna(v)]
        # Try to coerce all to integers for numeric sort
        coerced = []
        all_numeric = True
        for v in vals:
            try:
                coerced.append(int(v))
            except (ValueError, TypeError):
                all_numeric = False
                break
        if all_numeric:
            return sorted(set(coerced))
        # Fallback to string sort for mixed types
        return sorted(set(vals), key=lambda x: str(x))

    idx_vals = sort_axis(d[index[0]].unique().tolist())
    col_vals = sort_axis(d[columns[0]].unique().tolist())
    piv = piv.reindex(index=idx_vals, columns=col_vals)

    plt.figure(figsize=(max(6, len(col_vals)*0.6), max(4, len(idx_vals)*0.5)))
    annot_df = format_annot(piv)
    cmap = 'RdBu_r' if diverging else 'viridis'
    kwargs = {'center': 0.0} if diverging else {}
    ax = sns.heatmap(piv, annot=annot_df, fmt='', cmap=cmap, cbar_kws={'label': value_col},
                     linewidths=0.5, linecolor='white', **kwargs)
    ax.set_title(title)
    ax.set_ylabel(index[0])
    ax.set_xlabel(columns[0])
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return True


def plot_anchors(df: pd.DataFrame, out_prefix: str, is_diff: bool):
    # Ensure anchor order
    anchor_order = ['noun1', 'last']
    if 'anchor' in df.columns:
        df = df[df['anchor'].isin(anchor_order)].copy()
        df['anchor'] = pd.Categorical(df['anchor'], categories=anchor_order, ordered=True)
    specs = [
        ('mean_corr_logits', 'Mean corr(logits_gen, logits_disc)', 'anchors_mean_corr'),
        ('std_corr_logits', 'Std corr(logits)', 'anchors_std_corr'),
        ('mean_KL', 'Mean KL(P_gen || P_disc)', 'anchors_mean_kl'),
        ('std_KL', 'Std KL', 'anchors_std_kl'),
        ('mean_JS', 'Mean JS(P_gen, P_disc)', 'anchors_mean_js'),
        ('std_JS', 'Std JS', 'anchors_std_js'),
        ('corr_gv_logitlens', 'corr(g^(L,anchor), v^(L,anchor))', 'anchors_corr_gv'),
    ]
    for col, title, suffix in specs:
        if is_diff:
            col = f"{col}_diff"
        out_path = f"{out_prefix}_{suffix}.png"
        ok = plot_heatmap_grid(df, index=['layer'], columns=['anchor'], value_col=col,
                               out_path=out_path, title=title + (" (Δ RA−Base)" if is_diff else ""),
                               diverging=is_diff)
        if ok:
            print(f"Saved: {out_path}")


def plot_crosslayer(df: pd.DataFrame, out_prefix: str, is_diff: bool):
    col = 'corr_g_last_vs_v_last'
    if is_diff:
        col = f'{col}_diff'
    out_path = f"{out_prefix}_crosslayer.png"
    ok = plot_heatmap_grid(df, index=['layer_gen'], columns=['layer_disc'], value_col=col,
                           out_path=out_path, title='corr(g^(Lg,last), v^(Ld,last))' + (" (Δ RA−Base)" if is_diff else ""),
                           diverging=is_diff)
    if ok:
        print(f"Saved: {out_path}")


def diff_join(df_base: pd.DataFrame, df_ra: pd.DataFrame, on_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
    m = pd.merge(df_ra[on_cols + metric_cols], df_base[on_cols + metric_cols], on=on_cols, suffixes=('_ra', '_base'))
    for col in metric_cols:
        m[f'{col}_diff'] = m[f'{col}_ra'] - m[f'{col}_base']
    return m


def main():
    ap = argparse.ArgumentParser(description='Plot logit-lens alignment heatmaps (anchors and crosslayer)')
    ap.add_argument('--anchors_json', type=str, required=False)
    ap.add_argument('--anchors_base_json', type=str, required=False)
    ap.add_argument('--anchors_ra_json', type=str, required=False)
    ap.add_argument('--crosslayer_json', type=str, required=False)
    ap.add_argument('--crosslayer_base_json', type=str, required=False)
    ap.add_argument('--crosslayer_ra_json', type=str, required=False)
    ap.add_argument('--output_prefix', type=str, default='logitlens')
    args = ap.parse_args()

    # Anchors single
    if args.anchors_json and not (args.anchors_base_json and args.anchors_ra_json):
        df = load_df(args.anchors_json)
        plot_anchors(df, args.output_prefix + '_anchors', is_diff=False)

    # Anchors base+ra+diff
    if args.anchors_base_json and args.anchors_ra_json:
        df_b = load_df(args.anchors_base_json)
        df_r = load_df(args.anchors_ra_json)
        # single-model plots
        plot_anchors(df_b, args.output_prefix + '_anchors_base', is_diff=False)
        plot_anchors(df_r, args.output_prefix + '_anchors_ra', is_diff=False)
        # diff plots
        on_cols = ['layer', 'anchor']
        metric_cols = ['mean_corr_logits', 'std_corr_logits', 'mean_KL', 'std_KL', 'mean_JS', 'std_JS', 'corr_gv_logitlens']
        df_d = diff_join(df_b, df_r, on_cols, metric_cols)
        plot_anchors(df_d, args.output_prefix + '_anchors_diff', is_diff=True)

    # Crosslayer single
    if args.crosslayer_json and not (args.crosslayer_base_json and args.crosslayer_ra_json):
        df = load_df(args.crosslayer_json)
        plot_crosslayer(df, args.output_prefix + '_crosslayer', is_diff=False)

    # Crosslayer base+ra+diff
    if args.crosslayer_base_json and args.crosslayer_ra_json:
        df_b = load_df(args.crosslayer_base_json)
        df_r = load_df(args.crosslayer_ra_json)
        # single-model plots
        plot_crosslayer(df_b, args.output_prefix + '_crosslayer_base', is_diff=False)
        plot_crosslayer(df_r, args.output_prefix + '_crosslayer_ra', is_diff=False)
        # diff
        on_cols = ['layer_gen', 'layer_disc']
        metric_cols = ['corr_g_last_vs_v_last']
        df_d = diff_join(df_b, df_r, on_cols, metric_cols)
        plot_crosslayer(df_d, args.output_prefix + '_crosslayer_diff', is_diff=True)


if __name__ == '__main__':
    main()

