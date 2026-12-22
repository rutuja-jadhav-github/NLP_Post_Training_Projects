"""
Experiment 2: split train-clean into two halves.

  train-A : used for SFT only
  train-B : never seen by SFT; used to sample answers and build DPO pairs

The split is random but fixed (seed), so it can be reproduced exactly.
Run once, on the Mac (no GPU needed), then commit the two new folders.
"""

import json
import random
import argparse

from datasets import load_from_disk

from prompt_response_token_analyser import DATA_DIR


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_split", type=str, default="train-clean")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_from_disk(f"{DATA_DIR}/{args.source_split}")
    print(f"Loaded {len(data)} examples from {args.source_split}")

    # shuffle the row numbers with a fixed seed, then take each half
    rows = list(range(len(data)))
    random.Random(args.seed).shuffle(rows)
    half = len(rows) // 2
    rows_a = sorted(rows[:half])
    rows_b = sorted(rows[half:])

    # keep_in_memory=True: don't write cache files into the dataset folder
    part_a = data.select(rows_a, keep_in_memory=True)
    part_b = data.select(rows_b, keep_in_memory=True)

    # no question may be in both halves
    ids_a = set(part_a["id"])
    ids_b = set(part_b["id"])
    assert len(ids_a & ids_b) == 0, "overlap between A and B"
    assert len(ids_a) + len(ids_b) == len(data), "examples lost in the split"

    part_a.save_to_disk(f"{DATA_DIR}/train-A")
    part_b.save_to_disk(f"{DATA_DIR}/train-B")

    # also keep a plain record of which ids went where
    with open(f"{DATA_DIR}/split_ids.json", "w") as f:
        json.dump({"seed": args.seed, "train-A": sorted(ids_a), "train-B": sorted(ids_b)}, f)

    print(f"train-A: {len(part_a)} examples -> {DATA_DIR}/train-A")
    print(f"train-B: {len(part_b)} examples -> {DATA_DIR}/train-B")
    print(f"ids saved to {DATA_DIR}/split_ids.json")
