#!/usr/bin/env python3
"""
Quick validator token-mass exploration:

1) For the discriminator prompt, gather per-example probabilities of each of 4 "Yes" token variants
   and 4 "No" token variants at the last position, and plot 2x4 histograms (top: Yes, bottom: No).
2) Plot the distribution of leftover probability mass: 1 - sum(prob over these 8 tokens).

Runs for one or multiple models (comma-separated --model_ids). Saves figures per model.
"""

import os
import sys
import argparse
from typing import List, Dict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt

# rankalign utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../rankalign/src"))
from utils import get_L_prompt  # noqa: E402


def init_model(model_id: str, device: str):
    torch_dtype = "auto"
    if 'gemma' in model_id:
        model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager", torch_dtype=torch_dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


@torch.no_grad()
def last_position_probs(model, tokenizer, prompts: List[str], device: str) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for p in tqdm(prompts, desc="forward", leave=False):
        ids = tokenizer(p, return_tensors="pt")['input_ids'].to(device)
        out_m = model(ids)
        logits = out_m.logits  # (1,T,V)
        probs = torch.softmax(logits[:, -1, :], dim=-1).squeeze(0).float().cpu().numpy()
        out.append(probs)
    return out


def main():
    ap = argparse.ArgumentParser(description="Validator yes/no token mass exploration")
    ap.add_argument("--model_ids", type=str, required=True, help="Comma-separated model ids to analyze")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--variation", type=str, default="0")
    ap.add_argument("--split_type", type=str, default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disc_shots", type=str, default="few")
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--single_token_nouns", action="store_true", default=False)
    ap.add_argument("--max_items", type=int, default=0, help="Optional cap on number of test items")
    ap.add_argument("--bins", type=int, default=50)
    args = ap.parse_args()

    # Output dir
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or os.path.join(script_dir, 'logitlens')
    os.makedirs(out_dir, exist_ok=True)

    # Load data (test set) via rankalign, with cwd workaround
    original_cwd = os.getcwd()
    try:
        os.chdir(os.path.join(script_dir, "../rankalign/src"))
        L_train, L_test, make_prompt = get_L_prompt('hypernym', args.split_type, args.seed, sample_negative=True, variation=args.variation)
    finally:
        os.chdir(original_cwd)
    items = L_test
    if args.max_items and args.max_items > 0:
        items = items[:args.max_items]

    # Prepare discriminator prompts (tokenizer-dependent filtering handled per-model below)
    prompts_disc = [make_prompt(it, style='discriminator', shots=args.disc_shots).prompt for it in items]

    model_ids = [m.strip() for m in args.model_ids.split(',') if m.strip()]

    for model_id in model_ids:
        print(f"[validator_token_mass] model: {model_id} | N={len(items)}")
        model, tokenizer = init_model(model_id, args.device)

        # Optional filter: require both nouns single-token (tokenizer-specific)
        cur_items = items
        cur_prompts_disc = prompts_disc
        if args.single_token_nouns:
            # Boundless DAS-style filtering: single-token completion in context and single-token noun1
            kept_mask = []
            for it, disc_p in zip(cur_items, cur_prompts_disc):
                # Use generator completion in-context check: "are a" + completion should tokenise to 3 tokens
                gen_p = make_prompt(it, style='generator', shots='zero').prompt
                completion = make_prompt(it, style='generator', shots='zero').completion
                test_phrase = "are a" + completion
                test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
                completion_ok = (len(test_tokens) == 3)
                # Single-token noun1 via "think " + noun1 -> 2 tokens
                noun_tokens = tokenizer.encode("think " + it.noun1, add_special_tokens=False)
                noun_ok = (len(noun_tokens) == 2)
                kept_mask.append(completion_ok and noun_ok)
            cur_items = [it for it, k in zip(cur_items, kept_mask) if k]
            cur_prompts_disc = [p for p, k in zip(cur_prompts_disc, kept_mask) if k]

        # Token ids for Yes/No variants (match earlier scripts) — use all 5 variants
        yes_words = ["Yes", " Yes", "YES", "yes", " yes"]
        no_words = ["No", " No", "NO", "no", " no"]
        # Pick 5 unique ids per class (deduplicate while preserving order)
        # We'll deduplicate ids while preserving a stable order
        def pick_first_k_ids(words: List[str], k: int) -> List[int]:
            seen = set()
            ids_out: List[int] = []
            for w in words:
                tid = tokenizer.encode(w)[-1]
                if tid not in seen:
                    seen.add(tid)
                    ids_out.append(tid)
                if len(ids_out) == k:
                    break
            # If fewer than k unique, pad by repeating last
            while len(ids_out) < k:
                ids_out.append(ids_out[-1])
            return ids_out

        yes_ids = pick_first_k_ids(yes_words, 5)
        no_ids = pick_first_k_ids(no_words, 5)
        yes_labels = [tokenizer.decode([tid]) for tid in yes_ids]
        no_labels = [tokenizer.decode([tid]) for tid in no_ids]

        # Collect per-example probabilities at last position
        probs_list = last_position_probs(model, tokenizer, cur_prompts_disc, args.device)

        # Build arrays
        yes_probs: Dict[int, List[float]] = {tid: [] for tid in yes_ids}
        no_probs: Dict[int, List[float]] = {tid: [] for tid in no_ids}
        leftover: List[float] = []
        for probs in probs_list:
            s_yes = 0.0
            s_no = 0.0
            for tid in yes_ids:
                val = float(probs[tid])
                yes_probs[tid].append(val)
                s_yes += val
            for tid in no_ids:
                val = float(probs[tid])
                no_probs[tid].append(val)
                s_no += val
            mass = 1.0 - (s_yes + s_no)
            leftover.append(mass)

        # Plot 2x5 histograms (Yes top, No bottom), x-axis fixed to [0,1]
        model_tag = model_id.replace('/', '_')
        fig, axes = plt.subplots(2, 5, figsize=(20, 6), constrained_layout=True)
        for j, tid in enumerate(yes_ids):
            ax = axes[0, j]
            ax.hist(yes_probs[tid], bins=args.bins, range=(0, 1), color='tab:green', alpha=0.8)
            ax.set_title(f"Yes: {yes_labels[j].replace(' ', '_')}")
            ax.set_xlabel("probability")
            ax.set_ylabel("count")
            ax.set_xlim(0, 1)
        for j, tid in enumerate(no_ids):
            ax = axes[1, j]
            ax.hist(no_probs[tid], bins=args.bins, range=(0, 1), color='tab:red', alpha=0.8)
            ax.set_title(f"No: {no_labels[j].replace(' ', '_')}")
            ax.set_xlabel("probability")
            ax.set_ylabel("count")
            ax.set_xlim(0, 1)
        fig.suptitle(f"Validator token probabilities at last position\n{model_id} (N={len(probs_list)})")
        out_path = os.path.join(out_dir, f"validator_token_probs_{model_tag}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"[validator_token_mass] saved: {out_path}")

        # Plot leftover mass histogram
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.hist(leftover, bins=args.bins, color='tab:blue', alpha=0.85)
        ax2.set_title("Leftover probability mass (1 - sum(Yes/No variants))")
        ax2.set_xlabel("probability mass")
        ax2.set_ylabel("count")
        out_path2 = os.path.join(out_dir, f"validator_leftover_mass_{model_tag}.png")
        fig2.savefig(out_path2, dpi=150, bbox_inches='tight')
        plt.close(fig2)
        print(f"[validator_token_mass] saved: {out_path2}")


if __name__ == "__main__":
    main()

