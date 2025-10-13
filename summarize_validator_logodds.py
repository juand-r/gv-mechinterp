import os
import math
import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse data-loading and prompt utilities from collect_gv_csv
import sys
import importlib.util


def _import_utils_module():
    repo_root = Path(__file__).resolve().parents[1]
    utils_path = repo_root / "rankalign" / "src" / "utils.py"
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
    utils_mod = _import_utils_module()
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
    """Replicate boundless DAS-style single-token filtering.

    - Completion is single token in generator context: len(tokenize("are a" + completion)) == 3
    - If require_both: noun1 is single token via len(tokenize("think " + noun1)) == 2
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


def summarize_for_model(model_id: str, device: str, variation: int, split_type: str, seed: int, single_token_nouns: bool) -> Dict[str, float]:
    utils_mod = _import_utils_module()
    make_prompt_hypernymy = utils_mod.make_prompt_hypernymy

    model, tokenizer = load_model_and_tokenizer(model_id, device)

    items = load_hypernym_items(variation=variation, split_type=split_type, seed=seed)
    if single_token_nouns:
        items = filter_single_token_boundless(items, tokenizer, variation, require_both=True)

    yes_tok = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_tok = tokenizer.encode(" No", add_special_tokens=False)[0]

    vals: List[float] = []
    for it in items:
        disc = make_prompt_hypernymy(it, style="discriminator", shots="few", variation=variation)
        probs_disc = get_last_token_probs(disc.prompt, model, tokenizer, device)
        p_yes = float(probs_disc[yes_tok])
        p_no = float(probs_disc[no_tok])
        v_logodds = math.log(max(p_yes, 1e-12)) - math.log(max(p_no, 1e-12))
        vals.append(v_logodds)

    arr = np.array(vals, dtype=float)
    return {
        "max_v_logodds": float(np.max(arr)) if arr.size else float("nan"),
        "min_v_logodds": float(np.min(arr)) if arr.size else float("nan"),
        "mean_v_logodds": float(np.mean(arr)) if arr.size else float("nan"),
        "count": int(arr.size),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_csv", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--variation", type=str, default="0")
    ap.add_argument("--split_type", type=str, default="random", choices=["random", "hyper", "both"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single_token_nouns", action="store_true")
    ap.add_argument("--models_base", type=str, default="/datastor1/jdr/lexical-inconsistency/nnsight/lex/models/")
    return ap.parse_args()


def get_models_list(base_dir: str) -> List[str]:
    names = [
        "v4-delta2.5-epoch2--hypernym",
        "v4-delta2.5-epoch2--hypernym-all",
        "v4-delta2.5-epoch2--hypernym-with-ref",
        "v4-delta2.5-epoch2--hypernym-with-ref-all",
        "v4-delta5-epoch2--hypernym",
        "v4-delta5-epoch3--hypernym",
        "v4-google--gemma-2-2b-delta0.15-epoch2--hypernym-all--d2g",
        "v4-google--gemma-2-2b-delta0.15-epoch2--hypernym-with-ref-all--d2g",
        "v4-google--gemma-2-2b-delta0.15-epoch3--hypernym-all--d2g",
        "v4-google--gemma-2-2b-delta0.15-epoch3--hypernym-with-ref-all--d2g",
        "v4-google--gemma-2-2b-delta2.5-epoch2--hypernym-all",
        "v4-google--gemma-2-2b-delta2.5-epoch2--hypernym-all--d2g",
        "v4-google--gemma-2-2b-delta2.5-epoch3--hypernym-all--d2g",
        "v4-meta-llama--Llama-3.2-3B-delta0.15-epoch2--hypernym-all--d2g",
        "v4-meta-llama--Llama-3.2-3B-delta0.15-epoch3--hypernym-all--d2g",
        "v4-meta-llama--Llama-3.2-3B-delta2.5-epoch2--hypernym",
        "v4-meta-llama--Llama-3.2-3B-delta2.5-epoch2--hypernym-all",
        "v4-meta-llama--Llama-3.2-3B-delta2.5-epoch3--hypernym",
        "v4-meta-llama--Llama-3.2-3B-delta2.5-epoch3--hypernym-all",
        "v5-google--gemma-2-2B-delta2.5-epoch1--hypernym-all--both--random--alpha0.5",
        "v5-google--gemma-2-2B-delta2.5-epoch2--hypernym-all--both--random--alpha0.5",
    ]
    return [os.path.join(base_dir, n) for n in names]


def main():
    args = parse_args()
    variation = int(args.variation) if str(args.variation).isdigit() else args.variation

    rows = []
    for model_path in get_models_list(args.models_base):
        name = os.path.basename(model_path.rstrip("/"))
        try:
            summary = summarize_for_model(
                model_id=model_path,
                device=args.device,
                variation=variation,
                split_type=args.split_type,
                seed=args.seed,
                single_token_nouns=args.single_token_nouns,
            )
            rows.append({
                "model_name": name,
                **summary,
            })
        except Exception as e:
            rows.append({
                "model_name": name,
                "max_v_logodds": float("nan"),
                "min_v_logodds": float("nan"),
                "mean_v_logodds": float("nan"),
                "count": 0,
                "error": str(e),
            })

    df = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(df)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()

