#!/usr/bin/env python3
"""
Logit-lens alignment diagnostics (Analysis #2 in diagnostics_plan.md)

For each (layer L, offset K):
  - Extract generator/validator hidden states at (L,K)
  - Map through final norm (if any) + lm_head to get logits_gen^(L,K), logits_disc^(L,K)
  - Compute per-example, over full vocab:
      corr_i = Pearson(logits_gen, logits_disc)
      KL_i = KL(P_gen || P_disc)
      JS_i = Jensen-Shannon(P_gen, P_disc)
  - Aggregate across examples: mean and std for corr, KL, JS
  - Compute g_i^(L,K) and v_i^(L,K) via softmax logits: log-odds as in eval
  - Compute Pearson corr across examples of {g_i^(L,K)} vs {v_i^(L,K)}

Outputs one JSON with a row per (layer, offset) including:
  mean_corr, std_corr, mean_KL, std_KL, mean_JS, std_JS, corr_gv_logitlens, n
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any

import numpy as np
import torch
from scipy.stats import pearsonr
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# rankalign utils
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


@torch.no_grad()
def hidden_to_logits(model, hs: torch.Tensor) -> torch.Tensor:
    """Map hidden states (B,T,d) at a given layer to logits (B,T,V) via final norm + lm_head if available."""
    # Try to apply final norm if present (e.g., Gemma's model.norm)
    normed = hs
    try:
        norm_mod = getattr(model, 'model', None)
        if norm_mod is not None and hasattr(norm_mod, 'norm'):
            normed = norm_mod.norm(hs)
    except Exception:
        normed = hs
    lm_head = model.get_output_embeddings()
    logits = lm_head(normed)
    return logits


@torch.no_grad()
def get_logits_at(model, tokenizer, prompts: List[str], device: str, layer_index: int, offset: int) -> List[np.ndarray]:
    out_list: List[np.ndarray] = []
    for p in tqdm(prompts, desc=f"L={layer_index} K={offset}", leave=False):
        ids = tokenizer(p, return_tensors="pt")["input_ids"].to(device)
        out = model(ids, output_hidden_states=True)
        hs = out.hidden_states[layer_index]  # (1,T,d)
        T = hs.shape[1]
        idx = T + offset if offset < 0 else offset
        if idx < 0:
            out_list.append(None)  # mark invalid
            continue
        idx = max(0, min(T - 1, idx))
        vec = hs[:, idx:idx+1, :]  # (1,1,d)
        logits = hidden_to_logits(model, vec).squeeze(0).squeeze(0).float().cpu().numpy()  # (V,)
        out_list.append(logits)
    return out_list


def safe_corr_vec(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return np.nan
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(pearsonr(a, b).statistic)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(np.maximum(p, 1e-45)) - np.log(np.maximum(m, 1e-45))))
    kl_qm = np.sum(q * (np.log(np.maximum(q, 1e-45)) - np.log(np.maximum(m, 1e-45))))
    return 0.5 * (kl_pm + kl_qm)


def main():
    ap = argparse.ArgumentParser(description="Logit-lens alignment diagnostics")
    ap.add_argument("--model_id", type=str, default="google/gemma-2-2b")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--variation", type=str, default="0")
    ap.add_argument("--split_type", type=str, default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=str, default="26")
    ap.add_argument("--gen_shots", type=str, default="zero")
    ap.add_argument("--disc_shots", type=str, default="few")
    ap.add_argument("--single_token_nouns", action="store_true", default=False)
    ap.add_argument("--output_dir", type=str, default=None, help="Directory to save JSONs (defaults to gv-mechinterp/logitlens)")
    ap.add_argument("--output_json", type=str, default=None, help="Filename for anchors JSON (auto-named if not provided)")
    ap.add_argument("--output_crosslayer_json", type=str, default=None,
                    help="Filename for crosslayer JSON (auto-named if not provided)")
    args = ap.parse_args()

    set_seed(args.seed)
    # Resolve output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or os.path.join(script_dir, 'logitlens')
    os.makedirs(out_dir, exist_ok=True)
    # Model tag for filenames
    model_tag = args.model_id.replace('/', '_')
    anchors_path = args.output_json or os.path.join(out_dir, f"logitlens_{model_tag}_anchors.json")
    crosslayer_path = args.output_crosslayer_json or os.path.join(out_dir, f"logitlens_{model_tag}_crosslayer.json")
    model, tokenizer = init_model(args.model_id, args.device)

    # Load data via rankalign (cwd fix)
    original_cwd = os.getcwd()
    try:
        os.chdir("/datastor1/jdr/gv-gap/rankalign/src")
        L_train, L_test, make_prompt = get_L_prompt('hypernym', args.split_type, args.seed, sample_negative=True, variation=args.variation)
    finally:
        os.chdir(original_cwd)
    items = L_test

    # Prompts (keep both filtered and unfiltered copies; cross-layer will use unfiltered)
    prompts_gen = [make_prompt(it, style='generator', shots=args.gen_shots).prompt for it in items]
    prompts_disc = [make_prompt(it, style='discriminator', shots=args.disc_shots).prompt for it in items]
    # Unfiltered copies for cross-layer analysis (optionally filtered by --single_token_nouns)
    items_all = list(L_test)
    if args.single_token_nouns:
        kept = []
        for it in items_all:
            n1_variants = [tokenizer.encode(" " + it.noun1, add_special_tokens=False), tokenizer.encode(it.noun1, add_special_tokens=False)]
            n2_variants = [tokenizer.encode(" " + it.noun2, add_special_tokens=False), tokenizer.encode(it.noun2, add_special_tokens=False)]
            n1_ok = any(len(v) == 1 for v in n1_variants)
            n2_ok = any(len(v) == 1 for v in n2_variants)
            if n1_ok and n2_ok:
                kept.append(it)
        items_all = kept
    prompts_gen_all = [make_prompt(it, style='generator', shots=args.gen_shots).prompt for it in items_all]
    prompts_disc_all = [make_prompt(it, style='discriminator', shots=args.disc_shots).prompt for it in items_all]

    # Anchor indices per example (generator/discriminator): noun1, last
    def find_anchor_indices(prompt: str, noun1: str) -> Dict[str, int] | None:
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        # noun1 single-token in context
        n1_variants = [tokenizer.encode(" " + noun1, add_special_tokens=False), tokenizer.encode(noun1, add_special_tokens=False)]
        def find_sub(seq, sub):
            for i in range(len(seq) - len(sub) + 1):
                if seq[i:i+len(sub)] == sub:
                    return i
            return None
        n1_pos = None
        for sub in n1_variants:
            if len(sub) == 1:
                pos = find_sub(ids, sub)
                if pos is not None:
                    n1_pos = pos
                    break
        if n1_pos is None:
            return None
        return {"noun1": n1_pos, "last": len(ids) - 1}

    anchors_gen = []
    anchors_disc = []
    kept_indices = []
    for i, it in enumerate(items):
        ag = find_anchor_indices(prompts_gen[i], it.noun1)
        ad = find_anchor_indices(prompts_disc[i], it.noun1)
        if ag is None or ad is None:
            continue
        # optional: enforce noun2 single-token in discriminator prompt
        if args.single_token_nouns:
            n2_variants = [tokenizer.encode(" " + it.noun2, add_special_tokens=False), tokenizer.encode(it.noun2, add_special_tokens=False)]
            n2_len_ok = any(len(v) == 1 for v in n2_variants)
            if not n2_len_ok:
                continue
        # sanity: tokens at noun1 should match between gen/disc (last may differ)
        ok = True
        gid = tokenizer(prompts_gen[i], add_special_tokens=False)["input_ids"][ag["noun1"]]
        did = tokenizer(prompts_disc[i], add_special_tokens=False)["input_ids"][ad["noun1"]]
        if gid != did:
            ok = False
        if not ok:
            continue
        anchors_gen.append(ag)
        anchors_disc.append(ad)
        kept_indices.append(i)
    # Filter to kept examples
    items = [items[i] for i in kept_indices]
    prompts_gen = [prompts_gen[i] for i in kept_indices]
    prompts_disc = [prompts_disc[i] for i in kept_indices]

    # Token ids for g/v
    yes_words = ["Yes", " Yes", "YES", "yes", " yes"]
    no_words = ["No", " No", "NO", "no", " no"]
    yids = [tokenizer.encode(w)[-1] for w in yes_words]
    nids = [tokenizer.encode(w)[-1] for w in no_words]
    target_ids = []
    for it in items:
        t = tokenizer(" " + it.noun2, add_special_tokens=False)["input_ids"]
        if len(t) == 0:
            t = tokenizer(it.noun2, add_special_tokens=False)["input_ids"]
        target_ids.append(t[0])

    # Parse layers list; support keyword 'all' for full range 0..26
    if args.layers.strip().lower() == "all":
        # Gemma-2-2b has 27 layers indexed 0..26
        layer_list = list(range(27))
    else:
        layer_list = [int(x) for x in args.layers.split(',') if x.strip() != ""]

    rows: List[Dict[str, Any]] = []

    # Build anchor list in fixed order
    anchor_names = ["noun1", "last"]

    for L in layer_list:
        # For each anchor, collect logits (gen/disc)
        logits_gen_by_anchor: Dict[str, List[np.ndarray]] = {k: [] for k in anchor_names}
        logits_disc_by_anchor: Dict[str, List[np.ndarray]] = {k: [] for k in anchor_names}
        # Iterate examples and extract logits at anchored positions
        for i in tqdm(range(len(items)), desc=f"L={L} anchors", leave=False):
            # forward once per prompt to get hs
            ids_g = tokenizer(prompts_gen[i], return_tensors="pt")["input_ids"].to(args.device)
            out_g = model(ids_g, output_hidden_states=True)
            hs_g = out_g.hidden_states[L]
            ids_d = tokenizer(prompts_disc[i], return_tensors="pt")["input_ids"].to(args.device)
            out_d = model(ids_d, output_hidden_states=True)
            hs_d = out_d.hidden_states[L]
            for key in anchor_names:
                gi = anchors_gen[i][key]
                di = anchors_disc[i][key]
                lg = hidden_to_logits(model, hs_g[:, gi:gi+1, :]).squeeze(0).squeeze(0).float().cpu().numpy()
                ld = hidden_to_logits(model, hs_d[:, di:di+1, :]).squeeze(0).squeeze(0).float().cpu().numpy()
                logits_gen_by_anchor[key].append(lg)
                logits_disc_by_anchor[key].append(ld)

        V = model.get_output_embeddings().weight.shape[0]
        V = model.get_output_embeddings().weight.shape[0]

        for key in anchor_names:
            corr_list = []
            kl_list = []
            js_list = []
            g_list = []
            v_list = []
            n_valid = 0
            for i in range(len(items)):
                lg = logits_gen_by_anchor[key][i]
                ld = logits_disc_by_anchor[key][i]
                if lg is None or ld is None:
                    continue
                # corr over logits (full vocab)
                c = safe_corr_vec(lg, ld)
                # probabilities
                pg = np.exp(lg - np.max(lg))
                pg = pg / np.sum(pg)
                pd = np.exp(ld - np.max(ld))
                pd = pd / np.sum(pd)
                # KL/JS
                kl = float(np.sum(pg * (np.log(np.maximum(pg, 1e-45)) - np.log(np.maximum(pd, 1e-45)))))
                js = float(js_divergence(pg, pd))
                # log-odds at (L,K)
                t_id = target_ids[i]
                p_t = float(pg[t_id])
                p_t = min(max(p_t, 1e-45), 1 - 1e-45)
                g_lk = np.log(p_t) - np.log(1 - p_t)
                p_yes = float(np.sum(pd[yids]))
                p_no = float(np.sum(pd[nids]))
                v_lk = np.log(max(p_yes, 1e-45)) - np.log(max(p_no, 1e-45))

                corr_list.append(c)
                kl_list.append(kl)
                js_list.append(js)
                g_list.append(g_lk)
                v_list.append(v_lk)
                n_valid += 1

            # aggregate
            mean_corr = float(np.nanmean(corr_list)) if n_valid > 0 else float('nan')
            std_corr = float(np.nanstd(corr_list)) if n_valid > 1 else float('nan')
            mean_kl = float(np.nanmean(kl_list)) if n_valid > 0 else float('nan')
            std_kl = float(np.nanstd(kl_list)) if n_valid > 1 else float('nan')
            mean_js = float(np.nanmean(js_list)) if n_valid > 0 else float('nan')
            std_js = float(np.nanstd(js_list)) if n_valid > 1 else float('nan')
            # corr across examples of g^(L,K) vs v^(L,K)
            corr_gv = float(pearsonr(g_list, v_list).statistic) if n_valid > 2 and np.std(g_list) > 1e-12 and np.std(v_list) > 1e-12 else float('nan')

            rows.append({
                'model_id': args.model_id,
                'layer': L,
                'anchor': key,
                'mean_corr_logits': mean_corr,
                'std_corr_logits': std_corr,
                'mean_KL': mean_kl,
                'std_KL': std_kl,
                'mean_JS': mean_js,
                'std_JS': std_js,
                'corr_gv_logitlens': corr_gv,
                'n_items': n_valid,
            })

    with open(anchors_path, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f"[logitlens] Saved {len(rows)} rows to {anchors_path}")

    # Cross-layer last-token grid: corr across examples of g^(Lg,last) vs v^(Ld,last)
    if crosslayer_path:
        # Match eval.py target token selection for generator: prefix "a "+noun2 and choose token at first_sw_token=2
        first_sw_token = 2
        target_ids_all = []
        for it in items_all:
            # Explicitly include special tokens so index 2 is the first subword of noun2
            tok_seq = tokenizer.encode("a " + it.noun2, add_special_tokens=True)
            if len(tok_seq) > first_sw_token:
                # Sanity check: decoded token at first_sw_token should include noun2 (ignoring leading space/case)
                piece = tokenizer.decode([tok_seq[first_sw_token]])
                assert it.noun2.lower() in piece.strip().lower(), f"Token at index {first_sw_token} does not match noun2. piece={repr(piece)}, noun2={it.noun2}"
                target_ids_all.append(tok_seq[first_sw_token])
            else:
                # Fallback: use space-prefixed noun2 first id
                t = tokenizer(" " + it.noun2, add_special_tokens=False)["input_ids"]
                t = t if len(t) > 0 else tokenizer(it.noun2, add_special_tokens=False)["input_ids"]
                target_ids_all.append(t[0])

        # Prepare last-token logits per layer using the UNFILTERED sets
        last = -1
        grid = []
        g_lists_by_L = {}
        v_lists_by_L = {}
        # Generator g^(Lg,last)
        for Lg in layer_list:
            lg_list = get_logits_at(model, tokenizer, prompts_gen_all, args.device, Lg, last)
            g_vals = []
            for i in range(len(items_all)):
                lg = lg_list[i]
                if lg is None:
                    g_vals.append(np.nan)
                    continue
                pg = np.exp(lg - np.max(lg)); pg = pg/np.sum(pg)
                t_id = target_ids_all[i]
                p_t = float(pg[t_id]); p_t = min(max(p_t, 1e-45), 1-1e-45)
                g_vals.append(np.log(p_t) - np.log(1-p_t))
            g_lists_by_L[Lg] = np.array(g_vals, dtype=np.float32)
        # Discriminator v^(Ld,last)
        for Ld in layer_list:
            ld_list = get_logits_at(model, tokenizer, prompts_disc_all, args.device, Ld, last)
            v_vals = []
            for i in range(len(items_all)):
                ld = ld_list[i]
                if ld is None:
                    v_vals.append(np.nan)
                    continue
                pd = np.exp(ld - np.max(ld)); pd = pd/np.sum(pd)
                p_yes = float(np.sum(pd[yids])); p_no = float(np.sum(pd[nids]))
                v_vals.append(np.log(max(p_yes,1e-45)) - np.log(max(p_no,1e-45)))
            v_lists_by_L[Ld] = np.array(v_vals, dtype=np.float32)
        # Correlations per (Lg, Ld)
        for Lg in layer_list:
            for Ld in layer_list:
                gvec = g_lists_by_L[Lg]
                vvec = v_lists_by_L[Ld]
                mask = np.isfinite(gvec) & np.isfinite(vvec)
                if mask.sum() > 2 and np.std(gvec[mask])>1e-12 and np.std(vvec[mask])>1e-12:
                    c = float(pearsonr(gvec[mask], vvec[mask]).statistic)
                else:
                    c = float('nan')
                grid.append({
                    'model_id': args.model_id,
                    'layer_gen': Lg,
                    'layer_disc': Ld,
                    'corr_g_last_vs_v_last': c,
                    'n_items': int(mask.sum()),
                })
        with open(crosslayer_path, 'w') as f:
            json.dump(grid, f, indent=2)
        print(f"[logitlens] Saved crosslayer {len(grid)} cells to {crosslayer_path}")


if __name__ == '__main__':
    main()

