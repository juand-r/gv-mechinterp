import os
import sys
import math
import argparse
from pathlib import Path
import importlib.util

import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer


def _import_utils_module():
    """Import rankalign/src/utils.py by absolute path and return the module."""
    repo_root = Path(__file__).resolve().parents[1]
    utils_path = repo_root / "rankalign" / "src" / "utils.py"
    # Ensure sibling imports inside utils.py (e.g., find_disjoint_sets) resolve
    utils_dir = str(utils_path.parent)
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    spec = importlib.util.spec_from_file_location("rankalign_utils", str(utils_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load utils.py at {utils_path}")
    module = importlib.util.module_from_spec(spec)
    loader = spec.loader
    assert loader is not None
    loader.exec_module(module)  # type: ignore
    return module


def load_hypernym_items(variation: int, split_type: str, seed: int):
    """Load hypernym items via rankalign/src/utils.get_L_prompt.

    Returns train+test concatenated.
    """
    utils_mod = _import_utils_module()
    # Ensure relative paths in utils (../data/...) resolve by chdir to src
    repo_root = Path(__file__).resolve().parents[1]
    utils_dir = repo_root / "rankalign" / "src"
    cur_dir = Path.cwd()
    try:
        os.chdir(utils_dir)
        L_train, L_test, _ = utils_mod.get_L_prompt(
            task="hypernym", split_type=split_type, seed=seed, variation=variation
        )
    finally:
        os.chdir(cur_dir)
    return L_train + L_test


def filter_single_token_boundless(items, tokenizer, variation, require_both=True):
    """Boundless DAS-style filtering: completion single-token in context; optionally noun1 single-token.
    Completion check: len(tokenize("are a" + completion)) == 3
    Noun1 check (if require_both): len(tokenize("think " + noun1)) == 2
    """
    utils_mod = _import_utils_module()
    make_prompt_hypernymy = utils_mod.make_prompt_hypernymy

    filtered = []
    for it in items:
        gen_prompt_obj = make_prompt_hypernymy(it, style="generator", shots="zero", variation=variation)
        test_phrase = "are a" + gen_prompt_obj.completion
        test_tokens = tokenizer.encode(test_phrase, add_special_tokens=False)
        completion_ok = len(test_tokens) == 3

        if require_both:
            noun_test = tokenizer.encode("think " + it.noun1, add_special_tokens=False)
            noun_ok = len(noun_test) == 2
        else:
            noun_ok = True

        if completion_ok and noun_ok:
            filtered.append(it)
    return filtered


def load_model_and_tokenizer(model_id: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        attn_implementation="eager",
        device_map=None,
    ).to(device)
    model.eval()
    return model, tok


@torch.no_grad()
def get_last_token_probs(prompt: str, model, tokenizer, device: str):
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    out = model(input_ids)
    log_probs = out.logits.log_softmax(-1)[0, -1].float().cpu()
    return log_probs.exp()


@torch.no_grad()
def get_first_completion_token_logprob(prompt: str, completion: str, model, tokenizer, device: str) -> float:
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    if len(comp_ids) == 0:
        return float("nan")
    input_ids = torch.tensor([prompt_ids.tolist() + comp_ids], device=device)
    out = model(input_ids)
    log_probs = out.logits.log_softmax(-1)[0]
    idx = len(prompt_ids) - 1
    tok_id = comp_ids[0]
    return float(log_probs[idx, tok_id].detach().cpu())


def compute_rows(items, model, tokenizer, device: str, variation: int):
    rows = []

    yes_tok = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_tok = tokenizer.encode(" No", add_special_tokens=False)[0]

    utils_mod = _import_utils_module()
    make_prompt_hypernymy = utils_mod.make_prompt_hypernymy

    for it in items:
        disc = make_prompt_hypernymy(it, style="discriminator", shots="few", variation=variation)
        probs_disc = get_last_token_probs(disc.prompt, model, tokenizer, device)
        p_yes = float(probs_disc[yes_tok])
        p_no = float(probs_disc[no_tok])
        p_rest = max(0.0, 1.0 - p_yes - p_no)
        v_logodds = math.log(max(p_yes, 1e-12)) - math.log(max(p_no, 1e-12))

        gen = make_prompt_hypernymy(it, style="generator", shots="zero", variation=variation)
        comp = " " + it.noun2
        logp_first = get_first_completion_token_logprob(gen.prompt, comp, model, tokenizer, device)
        p_noun2 = float(math.exp(logp_first))
        g_logodds = math.log(max(p_noun2, 1e-12)) - math.log(max(1.0 - p_noun2, 1e-12))

        rows.append({
            "noun1": it.noun1,
            "noun2": it.noun2,
            "taxo": it.taxonomic,
            "sim": it.sim,
            "p_yes": p_yes,
            "p_no": p_no,
            "p_rest": p_rest,
            "v_logodds_yes": v_logodds,
            "p_noun2": p_noun2,
            "g_logodds_noun2": g_logodds,
        })
    return rows


def save_csv(rows, out_path: str):
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def load_gv_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--variation", type=str, default="0")
    ap.add_argument("--split_type", type=str, default="random", choices=["random", "hyper", "both"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single_token_nouns", action="store_true")
    ap.add_argument("--output_csv", type=str, required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    variation = int(args.variation) if str(args.variation).isdigit() else args.variation

    items = load_hypernym_items(variation=variation, split_type=args.split_type, seed=args.seed)

    model, tokenizer = load_model_and_tokenizer(args.model_id, args.device)

    if args.single_token_nouns:
        items = filter_single_token_boundless(items, tokenizer, variation, require_both=True)

    rows = compute_rows(items, model, tokenizer, device=args.device, variation=variation)
    save_csv(rows, args.output_csv)
    print(f"Saved {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()

