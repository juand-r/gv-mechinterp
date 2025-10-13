#!/usr/bin/env python3
import os
import json
import argparse
from typing import List

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from transformers import AutoTokenizer


def load_records(json_path: str) -> pd.DataFrame:
    with open(json_path, 'r') as f:
        recs = json.load(f)
    return pd.DataFrame(recs)


def build_labels_from_prompt(tokenizer, prompt: str, positions: list, word: str = None, hypernym: str = None) -> list:
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    T = len(ids)
    labels = []
    for off in positions:
        idx = max(0, min(T - 1, T + off if off < 0 else off))
        piece = tokenizer.decode([ids[idx]]).strip()
        if word:
            if piece.lower() == word.lower():
                piece = "noun1"
        if hypernym:
            if piece.lower() == hypernym.lower():
                piece = "noun2"
        labels.append(piece)
    return labels


def plot_heatmap(df: pd.DataFrame, value_col: str, out_path: str, title: str, *, positions: list,
                 gen_labels: list | None = None, disc_labels: list | None = None):
    d = df.copy()
    if value_col not in d.columns:
        return False
    if not d[value_col].notna().any():
        return False

    layers = sorted(d['layer'].dropna().unique().tolist())
    # positions provided by caller to ensure consistent labeling order
    piv = d.pivot_table(index='layer', columns='position_offset', values=value_col, aggfunc='mean')
    piv = piv.reindex(index=layers, columns=positions)

    plt.figure(figsize=(max(6, len(positions)*0.6), max(4, len(layers)*0.4)))
    # annotations two decimals w/o leading zero
    def fmt_val(v):
        if pd.isna(v):
            return ""
        s = f"{v:.2f}"
        if 0 <= v < 1 and s.startswith('0'):
            s = s[1:]
        if -1 < v < 0 and s.startswith('-0'):
            s = '-' + s[2:]
        return s
    annot_df = piv.applymap(fmt_val)
    # Choose colormap: diverging for diffs, sequential otherwise
    is_diff = value_col.endswith('_diff')
    cmap = 'RdBu_r' if is_diff else 'viridis'
    # Center at 0 for diffs to distinguish positive vs negative
    heatmap_kwargs = {'center': 0.0} if is_diff else {}
    ax = sns.heatmap(piv, annot=annot_df, fmt='', cmap=cmap, cbar_kws={'label': value_col},
                     linewidths=0.5, linecolor='white', **heatmap_kwargs)
    ax.set_title(title)
    ax.set_ylabel('layer')
    ax.set_xlabel('token (from end)')
    # Choose labels: validator metrics (h_disc/yesno) use disc_labels; generator metrics use gen_labels
    # Use discriminator labels only when the metric is computed from h_disc (validator hidden states)
    xlabels = disc_labels if (('h_disc' in value_col) or ('hdisc' in value_col)) else gen_labels
    if not xlabels or len(xlabels) != len(positions):
        xlabels = [str(p) for p in positions]
    ax.set_xticklabels(xlabels, rotation=45, ha='right')
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return True


def main():
    ap = argparse.ArgumentParser(description='Plot readout-geometry heatmaps from JSON')
    ap.add_argument('--json_path', type=str, required=False, help='Single-model JSON path (for non-diff plots)')
    ap.add_argument('--base_json', type=str, required=False, help='Base model JSON (for diff)')
    ap.add_argument('--ra_json', type=str, required=False, help='RankAligned model JSON (for diff)')
    ap.add_argument('--output_prefix', type=str, default='readout_geom')
    # Optional tokenizer-based x-labels
    ap.add_argument('--model_id', type=str, default='google/gemma-2-2b')
    ap.add_argument('--gen_prompt', type=str, default='')
    ap.add_argument('--disc_prompt', type=str, default='')
    ap.add_argument('--example_word', type=str, default='corgis')
    ap.add_argument('--example_hypernym', type=str, default='dogs')
    args = ap.parse_args()

    # Diff mode if both base_json and ra_json provided
    if args.base_json and args.ra_json:
        df_base = load_records(args.base_json)
        df_ra = load_records(args.ra_json)
        # Inner join on layer and position_offset
        on_cols = ['layer', 'position_offset']
        # Select metric columns present in both
        metric_cols = [
            'cos_e_target_vs_yesno_mean',
            'corr_hgen_dot_etarget_vs_g',
            'corr_hdisc_dot_yesno_vs_v',
            'corr_hgen_dot_yesno_vs_v',
            'corr_hdisc_dot_etarget_vs_g',
        ]
        # Merge
        m = pd.merge(df_ra[on_cols + metric_cols], df_base[on_cols + metric_cols], on=on_cols, suffixes=('_ra', '_base'))
        # Compute diffs (RA - Base)
        for col in metric_cols:
            m[f'{col}_diff'] = m[f'{col}_ra'] - m[f'{col}_base']
        # Prepare for plotting
        out_dir = os.path.dirname(args.base_json)
        positions = sorted([int(x) for x in m['position_offset'].dropna().unique().tolist()])
        # Optional tokenizer-based labels
        gen_labels = disc_labels = None
        if args.gen_prompt or args.disc_prompt:
            try:
                tok = AutoTokenizer.from_pretrained(args.model_id)
                gen_labels = build_labels_from_prompt(tok, args.gen_prompt, positions, word=args.example_word, hypernym=args.example_hypernym) if args.gen_prompt else None
                disc_labels = build_labels_from_prompt(tok, args.disc_prompt, positions, word=args.example_word, hypernym=args.example_hypernym) if args.disc_prompt else None
            except Exception:
                gen_labels = disc_labels = None

        specs = [
            (f'{"cos_e_target_vs_yesno_mean"}_diff', 'Δ cos(e_target, Yes−No) (RA−Base)', 'cos_etarget_yesno_diff'),
            (f'{"corr_hgen_dot_etarget_vs_g"}_diff', 'Δ corr(h_gen·e_target, g) (RA−Base)', 'corr_hgen_etarget_g_diff'),
            (f'{"corr_hdisc_dot_yesno_vs_v"}_diff', 'Δ corr(h_disc·(Yes−No), v) (RA−Base)', 'corr_hdisc_yesno_v_diff'),
            (f'{"corr_hgen_dot_yesno_vs_v"}_diff', 'Δ corr(h_gen·(Yes−No), v) (RA−Base)', 'corr_hgen_yesno_v_diff'),
            (f'{"corr_hdisc_dot_etarget_vs_g"}_diff', 'Δ corr(h_disc·e_target, g) (RA−Base)', 'corr_hdisc_etarget_g_diff'),
        ]

        for col, title, suffix in specs:
            out_path = os.path.join(out_dir, f"{args.output_prefix}_{suffix}.png")
            ok = plot_heatmap(m.rename(columns={'position_offset': 'position_offset'}), col, out_path, title, positions=positions, gen_labels=gen_labels, disc_labels=disc_labels)
            if ok:
                print(f"Saved: {out_path}")
        return

    # Single-model mode
    if not args.json_path:
        raise SystemExit('Provide --json_path or both --base_json and --ra_json')
    df = load_records(args.json_path)
    out_dir = os.path.dirname(args.json_path)
    positions = sorted([int(x) for x in df['position_offset'].dropna().unique().tolist()])
    gen_labels = disc_labels = None
    if args.gen_prompt or args.disc_prompt:
        try:
            tok = AutoTokenizer.from_pretrained(args.model_id)
            if args.gen_prompt:
                gen_labels = build_labels_from_prompt(tok, args.gen_prompt, positions, word=args.example_word, hypernym=args.example_hypernym)
            if args.disc_prompt:
                disc_labels = build_labels_from_prompt(tok, args.disc_prompt, positions, word=args.example_word, hypernym=args.example_hypernym)
        except Exception:
            gen_labels = disc_labels = None

    specs = [
        ('cos_e_target_vs_yesno_mean', 'Cosine(e_target, e_yes−e_no) (mean)', 'cos_etarget_yesno'),
        ('corr_hgen_dot_etarget_vs_g', 'corr(h_gen·e_target, g)', 'corr_hgen_etarget_g'),
        ('corr_hdisc_dot_yesno_vs_v', 'corr(h_disc·(Yes−No), v)', 'corr_hdisc_yesno_v'),
        ('corr_hgen_dot_yesno_vs_v', 'corr(h_gen·(Yes−No), v)', 'corr_hgen_yesno_v'),
        ('corr_hdisc_dot_etarget_vs_g', 'corr(h_disc·e_target, g)', 'corr_hdisc_etarget_g'),
    ]

    for col, title, suffix in specs:
        out_path = os.path.join(out_dir, f"{args.output_prefix}_{suffix}.png")
        ok = plot_heatmap(df, col, out_path, title, positions=positions, gen_labels=gen_labels, disc_labels=disc_labels)
        if ok:
            print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()

