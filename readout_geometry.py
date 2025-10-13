#!/usr/bin/env python3
"""
Readout-direction geometry diagnostics (Analysis #1 in diagnostics_plan.md)

Purpose
-------
Quantify when/where generator (h_gen) and validator (h_disc) hidden states carry
linearly readable evidence for their respective decisions, and whether they
carry each other's signals. We do this by projecting hidden states onto fixed
readout directions and correlating those 1D projections with final-layer log-odds.

Key Objects
-----------
- E ∈ R[V×d]: output embedding / lm_head (rows are token readout vectors)
- e_target(i) = E[t_target(i)]: generator target direction (noun2 for example i)
- e_yes−e_no = mean_t∈Yes E[t] − mean_t∈No E[t]: validator decision direction

- h_gen^(L,K)(i): generator hidden state for example i at layer L, offset K
  (offsets are from end; −1 last token, −2 second-to-last, etc.)
- h_disc^(L,K)(i): validator hidden state for example i at layer L, offset K

- g_i, v_i: final-layer, last-token log-odds per example i
  g = log p_gen(target) − log(1 − p_gen(target))
  v = log ΣYes p_disc − log ΣNo p_disc
  (These are computed from the model outputs, not via logit-lens.)

For each (L, K), we compute across examples i:
  1) cos(e_target(i), e_yes−e_no)   [averaged over i]
  2) corr(h_gen^(L,K)(i) · e_target(i), g_i)
  3) corr(h_disc^(L,K)(i) · (e_yes−e_no), v_i)
  4) corr(h_gen^(L,K)(i) · (e_yes−e_no), v_i)        (cross-readout)
  5) corr(h_disc^(L,K)(i) · e_target(i), g_i)        (cross-readout)

Interpretation
--------------
- (2) and (3): when/where each pathway’s evidence becomes linearly readable.
- (4) and (5): whether generator/validator states already carry the other side’s
  signal (shared evidence).
- cos(e_target, e_yes−e_no): readout geometry (unchanged by hidden states).

Notes
-----
- We enforce identical discriminator templates with single-token nouns so that
  offsets align across examples; out-of-range offsets are clamped at index 0
  for hidden extraction (and can cause early-layer low variance/NaNs).
- We do not use logit-lens to recompute g^(L,K), v^(L,K); we correlate projections
  at (L,K) with final g, v to identify emergence relative to the final decisions.
"""
import os
import sys
import json
import argparse
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
from scipy.stats import pearsonr
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# Add rankalign utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../rankalign/src"))
from utils import get_L_prompt  # noqa: E402


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def build_prompts(L_items, make_prompt, gen_shots: str, disc_shots: str) -> Tuple[List[str], List[str], List[int]]:
    prompts_gen, prompts_disc, target_token_ids = [], [], []
    for item in L_items:
        pg = make_prompt(item, style='generator', shots=gen_shots).prompt
        pd = make_prompt(item, style='discriminator', shots=disc_shots).prompt
        prompts_gen.append(pg)
        prompts_disc.append(pd)
        target_token_ids.append(None)  # placeholder; we'll derive per-example noun2 id below
    return prompts_gen, prompts_disc, target_token_ids


def single_token_template_filter(items: List, tokenizer, make_prompt, gen_shots: str, disc_shots: str) -> List:
    """Keep items where noun1 and noun2 are single tokens IN CONTEXT and templates match except nouns.

    We tokenize the discriminator prompt, find noun1/noun2 occurrences, require each to be exactly one token,
    and enforce identical templates by masking those two positions.
    """
    filtered = []
    ref_masked = None
    for item in items:
        pd = make_prompt(item, style='discriminator', shots=disc_shots).prompt
        ids = tokenizer(pd, add_special_tokens=False)["input_ids"]

        # Candidate tokenizations for nouns (prefer leading-space form)
        n1_cands = [tokenizer.encode(" " + item.noun1, add_special_tokens=False), tokenizer.encode(item.noun1, add_special_tokens=False)]
        n2_cands = [tokenizer.encode(" " + item.noun2, add_special_tokens=False), tokenizer.encode(item.noun2, add_special_tokens=False)]

        # Select the variant that appears in-context and is length 1
        def find_pos(seq, sub):
            for i in range(len(seq) - len(sub) + 1):
                if seq[i:i+len(sub)] == sub:
                    return i
            return None

        n1_ids = None
        n1_pos = None
        for cand in n1_cands:
            pos = find_pos(ids, cand)
            if pos is not None and len(cand) == 1:
                n1_ids = cand
                n1_pos = pos
                break

        n2_ids = None
        n2_pos = None
        for cand in n2_cands:
            pos = find_pos(ids, cand)
            if pos is not None and len(cand) == 1:
                n2_ids = cand
                n2_pos = pos
                break

        if n1_pos is None or n2_pos is None:
            continue

        masked = list(ids)
        masked[n1_pos] = -1
        masked[n2_pos] = -2

        if ref_masked is None:
            ref_masked = masked
            filtered.append(item)
            continue

        if len(masked) != len(ref_masked):
            continue

        ok = True
        for j in range(len(masked)):
            if ref_masked[j] in (-1, -2):
                continue
            if masked[j] != ref_masked[j]:
                ok = False
                break
        if ok:
            filtered.append(item)
    return filtered


@torch.no_grad()
def forward_hidden(model, tokenizer, prompts: List[str], device: str, layer_index: int, offset: int, desc: str = "") -> np.ndarray:
    H = []
    for p in tqdm(prompts, desc=desc, leave=False):
        ids = tokenizer(p, return_tensors="pt")["input_ids"].to(device)
        out = model(ids, output_hidden_states=True)
        hs = out.hidden_states[layer_index]  # (1, T, d)
        T = hs.shape[1]
        idx = max(0, min(T - 1, T + offset if offset < 0 else offset))
        vec = hs[:, idx, :].squeeze(0).detach().float().cpu().numpy()
        H.append(vec)
    return np.stack(H, axis=0)


@torch.no_grad()
def compute_final_logodds(model, tokenizer, items, make_prompt, gen_shots: str, disc_shots: str, device: str) -> Tuple[np.ndarray, np.ndarray]:
    # Use only single tokens: " Yes" and " No" for validator
    yids = [tokenizer.encode(" Yes")[-1]]
    nids = [tokenizer.encode(" No")[-1]]
    g_vals, v_vals = [], []
    for it in items:
        pg = make_prompt(it, style='generator', shots=gen_shots).prompt
        pd = make_prompt(it, style='discriminator', shots=disc_shots).prompt
        # generator
        ids = tokenizer(pg, return_tensors="pt")["input_ids"].to(device)
        out = model(ids, output_hidden_states=True)
        logits = out.logits[:, -1, :].squeeze(0).float().cpu()
        probs = torch.softmax(logits, dim=-1)
        # target token id (prefer leading-space form)
        t_ids = tokenizer(" " + it.noun2, add_special_tokens=False)["input_ids"]
        if len(t_ids) == 0:
            t_ids = tokenizer(it.noun2, add_special_tokens=False)["input_ids"]
        t_id = t_ids[0]
        p = float(probs[t_id].item())
        p = min(max(p, 1e-45), 1 - 1e-45)
        g_vals.append(np.log(p) - np.log(1 - p))
        # validator
        ids = tokenizer(pd, return_tensors="pt")["input_ids"].to(device)
        out = model(ids, output_hidden_states=True)
        logits = out.logits[:, -1, :].squeeze(0).float().cpu()
        probs = torch.softmax(logits, dim=-1)
        p_yes = float(probs[yids].sum().item())
        p_no = float(probs[nids].sum().item())
        v_vals.append(np.log(max(p_yes, 1e-45)) - np.log(max(p_no, 1e-45)))
    return np.array(g_vals, dtype=np.float32), np.array(v_vals, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="Readout-direction geometry diagnostics")
    ap.add_argument("--model_id", type=str, default="google/gemma-2-2b")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--variation", type=str, default="0")
    ap.add_argument("--split_type", type=str, default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=str, default="26")
    ap.add_argument("--positions", type=str, default="-1")
    ap.add_argument("--gen_shots", type=str, default="zero")
    ap.add_argument("--disc_shots", type=str, default="few")
    ap.add_argument("--single_token_nouns", action="store_true", default=True)
    ap.add_argument("--output_json", type=str, default="readout_geometry.json")
    args = ap.parse_args()

    set_seed(args.seed)
    model, tokenizer = init_model(args.model_id, args.device)

    # Load data (rankalign utils expect cwd at rankalign/src)
    original_cwd = os.getcwd()
    try:
        os.chdir("/datastor1/jdr/gv-gap/rankalign/src")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', args.split_type, args.seed, sample_negative=True, variation=args.variation)
    finally:
        os.chdir(original_cwd)
    items = L_test  # analyze test by default

    if args.single_token_nouns:
        items = single_token_template_filter(items, tokenizer, make_prompt, args.gen_shots, args.disc_shots)

    # Final-layer final-token log-odds
    g_vals, v_vals = compute_final_logodds(model, tokenizer, items, make_prompt, args.gen_shots, args.disc_shots, args.device)

    # Readout vectors
    E = model.get_output_embeddings().weight.detach().float().cpu()
    # Validator readout direction: use only " Yes" minus " No"
    e_yes = E[tokenizer.encode(" Yes")[-1]]
    e_no = E[tokenizer.encode(" No")[-1]]
    e_yes_no = (e_yes - e_no).numpy()

    # target rows per item
    e_targets = []
    for it in items:
        t_ids = tokenizer(" " + it.noun2, add_special_tokens=False)["input_ids"]
        if len(t_ids) == 0:
            t_ids = tokenizer(it.noun2, add_special_tokens=False)["input_ids"]
        e_targets.append(E[t_ids[0]].numpy())
    e_targets = np.stack(e_targets, axis=0)  # per-item target readout

    # Geometry over layers/positions
    layer_list = [int(x) for x in args.layers.split(',') if x.strip() != ""]
    pos_list = [int(x) for x in args.positions.split(',') if x.strip() != ""]

    results: List[Dict[str, Any]] = []

    total_steps = len(layer_list) * len(pos_list)
    step = 0
    print(f"[readout-geometry] items={len(items)}, layers={layer_list}, positions={pos_list}, total_steps={total_steps}")
    for L in layer_list:
        # precompute hidden states for both prompts at positions
        prompts_gen, prompts_disc, _ = build_prompts(items, make_prompt, args.gen_shots, args.disc_shots)
        H_gen_pos: Dict[int, np.ndarray] = {}
        H_disc_pos: Dict[int, np.ndarray] = {}
        for K in pos_list:
            H_gen_pos[K] = forward_hidden(
                model, tokenizer, prompts_gen, args.device, layer_index=L, offset=K,
                desc=f"L={L} K={K} gen"
            )
            H_disc_pos[K] = forward_hidden(
                model, tokenizer, prompts_disc, args.device, layer_index=L, offset=K,
                desc=f"L={L} K={K} disc"
            )

        for K in pos_list:
            step += 1
            if step % 1 == 0:
                print(f"[readout-geometry] processing L={L}, K={K} ({step}/{total_steps})")
            Hgen = H_gen_pos[K]
            Hdisc = H_disc_pos[K]

            # cos(e_target, e_yes−e_no): average across items (using per-item e_target)
            # we can report mean cosine between each e_target[i] and the shared e_yes_no
            cos_vals = []
            for i in range(len(items)):
                a = e_targets[i]
                b = e_yes_no
                denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                cos_vals.append(float(np.dot(a, b) / denom))
            cos_mean = float(np.mean(cos_vals))

            # Projections
            proj_gen_target = np.einsum('nd,nd->n', Hgen, e_targets)
            proj_disc_yesno = np.dot(Hdisc, e_yes_no)
            proj_gen_yesno = np.dot(Hgen, e_yes_no)
            proj_disc_target = np.einsum('nd,nd->n', Hdisc, e_targets)

            # Correlations with final-layer log-odds
            def safe_corr(x, y):
                if np.std(x) == 0 or np.std(y) == 0:
                    return float('nan')
                return float(pearsonr(x, y).statistic)

            corr_gen_self = safe_corr(proj_gen_target, g_vals)
            corr_disc_self = safe_corr(proj_disc_yesno, v_vals)
            corr_cross_g = safe_corr(proj_gen_yesno, v_vals)
            corr_cross_d = safe_corr(proj_disc_target, g_vals)

            results.append({
                "model_id": args.model_id,
                "layer": L,
                "position_offset": K,
                "cos_e_target_vs_yesno_mean": cos_mean,
                "corr_hgen_dot_etarget_vs_g": corr_gen_self,
                "corr_hdisc_dot_yesno_vs_v": corr_disc_self,
                "corr_hgen_dot_yesno_vs_v": corr_cross_g,
                "corr_hdisc_dot_etarget_vs_g": corr_cross_d,
                "n_items": len(items),
            })

    with open(args.output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[readout-geometry] Saved {len(results)} rows to {args.output_json}")


if __name__ == "__main__":
    main()

