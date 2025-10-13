#!/usr/bin/env python3
"""
Train a linear probe on layer/position activations to predict the validator label
on hypernym discriminator prompts, and compare against a validator log-prob baseline.

- Dataset and prompts come from rankalign/src/utils.py
- Hidden states are extracted from a chosen transformer layer at the final token
  position that produces the next-token logits for the discriminator answer.
"""

import os
import sys
import argparse
import json
from typing import List, Tuple, Dict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add rankalign utilities to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../rankalign/src"))
from utils import get_L_prompt, make_prompt_hypernymy, get_final_logit_prob  # noqa: E402


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace("/", "_")


def build_prompts_and_labels(
    items: List, variation,
    style: str = "discriminator",
    shots: str = "zero",
) -> Tuple[List[str], np.ndarray]:
    prompts: List[str] = []
    labels: List[int] = []
    for item in items:
        pc = make_prompt_hypernymy(item, style=style, shots=shots, neg=False, variation=variation)
        prompts.append(pc.prompt)
        labels.append(1 if getattr(item, "taxonomic") == "yes" else 0)
    return prompts, np.array(labels, dtype=np.int64)


@torch.no_grad()
def compute_hidden_at_offset(
    model, tokenizer, device: str, prompts: List[str], layer_index: int, position_offset: int
) -> np.ndarray:
    X: List[np.ndarray] = []
    for prompt in prompts:
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
        outputs = model(input_ids, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple: len = num_layers + 1
        # hidden_states[k]: (batch, seq_len, hidden_size). k=0 is embeddings
        hs = hidden_states[layer_index]  # (1, seq_len, hidden)
        seq_len = hs.shape[1]
        idx = seq_len + position_offset if position_offset < 0 else position_offset
        idx = max(0, min(seq_len - 1, idx))
        token_vec = hs[:, idx, :]  # (1, hidden_size)
        X.append(token_vec.squeeze(0).detach().float().cpu().numpy())
    return np.stack(X, axis=0)


def get_token_at_offset(tokenizer, prompt: str, position_offset: int) -> Tuple[int, str]:
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()
    seq_len = len(ids)
    idx = seq_len + position_offset if position_offset < 0 else position_offset
    idx = max(0, min(seq_len - 1, idx))
    tok_id = ids[idx]
    tok_str = tokenizer.decode([tok_id])
    return tok_id, tok_str


@torch.no_grad()
def compute_disc_logodds_baseline(
    model, tokenizer, device: str, prompts: List[str]
) -> np.ndarray:
    # Mirror eval.py behavior: aggregate multiple Yes/No surface forms
    yes_words = ["Yes", " Yes", "YES", "yes", " yes"]
    no_words = ["No", " No", "NO", "no", " no"]
    yestoks = [tokenizer.encode(w)[-1] for w in yes_words]
    notoks = [tokenizer.encode(w)[-1] for w in no_words]

    scores: List[float] = []
    for prompt in prompts:
        probs = get_final_logit_prob(prompt, model, tokenizer, device=device)
        p_yes = torch.sum(probs[yestoks])
        p_no = torch.sum(probs[notoks])
        # Match eval.py behavior: take logs, then handle inf by truncation
        lgo_tensor = torch.log(p_yes) - torch.log(p_no)
        lgo = lgo_tensor.detach().cpu().item()
        if not np.isfinite(lgo):
            lgo = 35.0
        scores.append(lgo)
    return np.array(scores, dtype=np.float32)


def evaluate_scores(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    # Accuracy/balanced accuracy at 0.5 threshold and ROC-AUC
    y_pred = (scores >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    # Handle edge cases for AUC (requires both classes present)
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, scores))
    else:
        auc = float("nan")
    return {"accuracy": acc, "balanced_accuracy": bacc, "roc_auc": auc}


def evaluate_logodds(y_true: np.ndarray, logodds: np.ndarray) -> Dict[str, float]:
    # Accuracy/balanced accuracy at threshold 0 to match eval.py; AUC over raw log-odds
    y_pred = (logodds > 0).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, logodds))
    else:
        auc = float("nan")
    return {"accuracy_at_0": acc, "balanced_accuracy_at_0": bacc, "roc_auc": auc}


def print_dataset_stats(name: str, items: List) -> None:
    try:
        num = len(items)
    except Exception:
        num = -1
    pos = sum(1 for x in items if getattr(x, "taxonomic", "").strip().lower() == "yes")
    neg = sum(1 for x in items if getattr(x, "taxonomic", "").strip().lower() == "no")
    print(f"[stats] {name}: n={num}, pos={pos}, neg={neg}, pos_frac={(pos/(pos+neg)) if (pos+neg)>0 else float('nan'):.3f}")


def filter_single_token_nouns(items: List, tokenizer, variation, shots: str) -> List:
    """Keep items where noun1 and noun2 are single-token AND the discriminator prompt
    has identical tokens across items except for the two noun tokens.

    We construct the discriminator prompt using make_prompt_hypernymy(style='discriminator').
    For the first valid item, we record the masked token sequence (masking noun1 and noun2
    token positions with -1). Subsequent items must match this masked sequence exactly.
    """
    filtered: List = []
    reference_masked: List[int] = []
    reference_len: int = -1

    for item in items:
        # Check single-token noun1 using a robust space-prefixed encode trick
        n1_check = tokenizer.encode("think " + item.noun1, add_special_tokens=False)
        noun1_ok = len(n1_check) == 2

        # Check single-token noun2
        n2_check = tokenizer.encode(" " + item.noun2, add_special_tokens=False)
        if len(n2_check) == 0:
            n2_check = tokenizer.encode(item.noun2, add_special_tokens=False)
        noun2_ok = len(n2_check) == 1

        if not (noun1_ok and noun2_ok):
            continue

        # Build discriminator prompt and tokenize
        pc = make_prompt_hypernymy(item, style="discriminator", shots=shots, variation=variation)
        toks = tokenizer.encode(pc.prompt, add_special_tokens=False)

        # Locate noun1 token (single id) - search for last occurrence
        n1_ids = tokenizer.encode(" " + item.noun1, add_special_tokens=False)
        if len(n1_ids) == 0:
            n1_ids = tokenizer.encode(item.noun1, add_special_tokens=False)
        n1_idx = None
        for i in range(len(toks) - len(n1_ids) + 1):
            if toks[i:i + len(n1_ids)] == n1_ids:
                n1_idx = i
        # Locate noun2 token (single id)
        n2_ids = tokenizer.encode(" " + item.noun2, add_special_tokens=False)
        if len(n2_ids) == 0:
            n2_ids = tokenizer.encode(item.noun2, add_special_tokens=False)
        n2_idx = None
        for i in range(len(toks) - len(n2_ids) + 1):
            if toks[i:i + len(n2_ids)] == n2_ids:
                n2_idx = i

        if n1_idx is None or n2_idx is None:
            # Cannot reliably locate nouns; skip
            continue

        # Create masked token sequence replacing noun positions with -1
        masked = list(toks)
        masked[n1_idx] = -1
        masked[n2_idx] = -2  # different marker to avoid accidental collisions

        if not filtered:
            reference_masked = masked
            reference_len = len(masked)
            filtered.append(item)
        else:
            if len(masked) != reference_len:
                continue
            # Compare all positions except the two noun slots (identified by markers in reference)
            ok = True
            for j in range(reference_len):
                if reference_masked[j] in (-1, -2):
                    # Skip noun positions in reference; allow any token here
                    continue
                if masked[j] != reference_masked[j]:
                    ok = False
                    break
            if ok:
                filtered.append(item)

    return filtered


def main():
    parser = argparse.ArgumentParser(description="Linear probe on validator hidden states")
    parser.add_argument("--model_id", type=str, default="google/gemma-2-2b")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--variation", type=str, default="kind-of")
    parser.add_argument("--split_type", type=str, default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layer", type=int, default=16, help="Hidden state index to use (1..num_layers). 0 is embeddings.")
    parser.add_argument("--layers", type=str, default="", help="Comma-separated list of layer indices to sweep. Overrides --layer if set.")
    parser.add_argument("--positions", type=str, default="-1", help="Comma-separated list of token position offsets (negative for from-end), e.g., '-10,-9,...,-1'.")
    parser.add_argument("--max_train", type=int, default=0, help="Optional cap on train examples; 0 means all")
    parser.add_argument("--max_test", type=int, default=0, help="Optional cap on test examples; 0 means all")
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for logistic regression")
    parser.add_argument("--output_dir", type=str, default="probe_results")
    parser.add_argument("--disc_shots", type=str, default="few", help="'zero' or 'few' for discriminator prompts (match eval.py)")
    parser.add_argument("--single_token_nouns", action="store_true", default=False, help="Filter to pairs where noun1 and noun2 are single-token.")
    parser.add_argument("--verbose", action="store_true", default=False, help="Print token strings at requested offsets during test.")
    parser.add_argument("--verbose_limit", type=int, default=5, help="Max number of test examples to print per offset when verbose.")
    parser.add_argument("--pair_probe", action="store_true", default=False, help="Enable pair probe: concat[hidden(layer,pos), input_embedding(noun2)] → binary LR over existing labels.")
    args = parser.parse_args()

    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    # Load model/tokenizer to match eval.py
    torch_dtype = "auto"
    if 'gemma' in args.model_id:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, attn_implementation="eager", torch_dtype=torch_dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch_dtype)
    model = model.to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    # Load data and prompts (rankalign utils expect to be run from its src dir)
    original_cwd = os.getcwd()
    try:
        os.chdir("/datastor1/jdr/gv-gap/rankalign/src")
        L_train, L_test, make_prompt = get_L_prompt(
            task='hypernym', split_type=args.split_type, seed=args.seed, sample_negative=True, variation=args.variation
        )
    finally:
        os.chdir(original_cwd)

    # Print pre-filter stats
    print_dataset_stats("train (pre-filter)", L_train)
    print_dataset_stats("test (pre-filter)", L_test)

    if args.single_token_nouns:
        L_train = filter_single_token_nouns(L_train, tokenizer, args.variation, args.disc_shots)
        L_test = filter_single_token_nouns(L_test, tokenizer, args.variation, args.disc_shots)
        # Print post-filter stats
        print_dataset_stats("train (single-token, template-locked)", L_train)
        print_dataset_stats("test (single-token, template-locked)", L_test)

    if args.max_train and args.max_train > 0:
        L_train = L_train[: args.max_train]
    if args.max_test and args.max_test > 0:
        L_test = L_test[: args.max_test]

    train_prompts, y_train = build_prompts_and_labels(L_train, args.variation, style="discriminator", shots=args.disc_shots)
    test_prompts, y_test = build_prompts_and_labels(L_test, args.variation, style="discriminator", shots=args.disc_shots)

    # Determine sweep sets
    if args.layers.strip():
        layer_list = [int(x) for x in args.layers.split(',') if x.strip() != ""]
    else:
        layer_list = [args.layer]
    pos_list = [int(x) for x in args.positions.split(',') if x.strip() != ""]

    # Baseline once (independent of layer/pos)
    baseline_logodds = compute_disc_logodds_baseline(model, tokenizer, args.device, test_prompts)
    baseline_metrics = evaluate_logodds(y_test, baseline_logodds)

    model_tag = sanitize_model_id(args.model_id)

    for layer_idx in layer_list:
        for pos_off in pos_list:
            # Features: hidden states at specified layer/position offset
            X_train = compute_hidden_at_offset(model, tokenizer, args.device, train_prompts, layer_index=layer_idx, position_offset=pos_off)
            X_test = compute_hidden_at_offset(model, tokenizer, args.device, test_prompts, layer_index=layer_idx, position_offset=pos_off)

            if args.verbose:
                limit = min(args.verbose_limit, len(test_prompts))
                print(f"[verbose] layer={layer_idx} pos_off={pos_off} showing {limit} test tokens:")
                for i in range(limit):
                    tok_id, tok_str = get_token_at_offset(tokenizer, test_prompts[i], pos_off)
                    print(f"  test[{i}] offset={pos_off} token_id={tok_id} token='{tok_str}'")

            # Train logistic regression probe on hidden-only features
            clf = LogisticRegression(penalty="l2", C=args.C, solver="liblinear", max_iter=1000, class_weight=None)
            clf.fit(X_train, y_train)
            probe_scores = clf.predict_proba(X_test)[:, 1]
            probe_metrics = evaluate_scores(y_test, probe_scores)

            # Optional: pair probe using input embedding of noun2 concatenated with hidden state
            pair_metrics = None
            if args.pair_probe:
                # Build noun2 input embeddings for each example
                emb_matrix = model.get_input_embeddings().weight.detach()
                def noun2_embed(items: List) -> np.ndarray:
                    vecs: List[np.ndarray] = []
                    for it in items:
                        # single-token noun2 id (prefer leading-space form)
                        ids = tokenizer(" " + it.noun2, add_special_tokens=False)["input_ids"]
                        if len(ids) == 0:
                            ids = tokenizer(it.noun2, add_special_tokens=False)["input_ids"]
                        if len(ids) != 1:
                            # fallback: take first piece
                            tok_id = ids[0]
                        else:
                            tok_id = ids[0]
                        v = emb_matrix[tok_id].detach().float().cpu().numpy()
                        vecs.append(v)
                    return np.stack(vecs, axis=0)

                E_train = noun2_embed(L_train)
                E_test = noun2_embed(L_test)

                # Concatenate [hidden, embedding]
                XE_train = np.concatenate([X_train, E_train], axis=1)
                XE_test = np.concatenate([X_test, E_test], axis=1)

                clf_pair = LogisticRegression(penalty="l2", C=args.C, solver="liblinear", max_iter=1000, class_weight=None)
                clf_pair.fit(XE_train, y_train)
                pair_scores = clf_pair.predict_proba(XE_test)[:, 1]
                pair_metrics = evaluate_scores(y_test, pair_scores)

            # Save results per layer/position
            summary = {
                "model_id": args.model_id,
                "variation": args.variation,
                "split_type": args.split_type,
                "seed": args.seed,
                "layer": layer_idx,
                "position_offset": pos_off,
                "single_token_nouns": bool(args.single_token_nouns),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "probe": probe_metrics,
                "baseline_disc_logodds": baseline_metrics,
            }
            if pair_metrics is not None:
                summary["pair_probe"] = pair_metrics
            os.makedirs(args.output_dir, exist_ok=True)
            summary_path = os.path.join(
                args.output_dir,
                f"summary_{model_tag}_layer{layer_idx}_pos{pos_off}_seed{args.seed}_var{args.variation}.json",
            )
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

