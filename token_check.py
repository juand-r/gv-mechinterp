#!/usr/bin/env python3
import argparse
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="google/gemma-2-2b")
    ap.add_argument("--word", type=str, default="corgis")
    ap.add_argument("--hypernym", type=str, default="dogs")
    ap.add_argument("--prefix_newlines", type=int, default=2, help="How many leading \n to include (default 2)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_id)

    nl = "\n" * args.prefix_newlines
    prompt = f"{nl}Do you think {args.word} are a {args.hypernym}? Answer:"

    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    pieces = [tok.decode([i]) for i in ids]

    # Find noun token start positions (search for last occurrences with a leading space when possible)
    w_ids = tok(" " + args.word, add_special_tokens=False)["input_ids"] or tok(args.word, add_special_tokens=False)["input_ids"]
    h_ids = tok(" " + args.hypernym, add_special_tokens=False)["input_ids"] or tok(args.hypernym, add_special_tokens=False)["input_ids"]

    wpos = None
    for i in range(len(ids) - len(w_ids) + 1):
        if ids[i : i + len(w_ids)] == w_ids:
            wpos = i
    hpos = None
    for i in range(len(ids) - len(h_ids) + 1):
        if ids[i : i + len(h_ids)] == h_ids:
            hpos = i

    print("prompt:")
    print(prompt)
    print("\nnum_tokens:", len(ids))
    print("tokens (index, piece):")
    for idx, p in enumerate(pieces):
        mark = ""
        if wpos is not None and wpos == idx:
            mark = "<-- noun1 start"
        if hpos is not None and hpos == idx:
            mark = (mark + " ").strip() + "<-- noun2 start"
        print(f"{idx:3d}: {repr(p)} {mark}")
    print("\nnoun1_ids:", w_ids, "start_index:", wpos)
    print("noun2_ids:", h_ids, "start_index:", hpos)


if __name__ == "__main__":
    main()

