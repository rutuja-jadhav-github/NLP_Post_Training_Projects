"""
Turn the saved samples into DPO training triples: (prompt, chosen, rejected).

For every training question with at least one wrong sample:
  prompt   = the same prompt the model saw in SFT
  chosen   = the gold answer (gold program + gold number)
  rejected = the first wrong sample the model wrote

Questions where all samples were right are skipped (nothing to reject).
Triples longer than MAX_LEN tokens are skipped, the same rule as in SFT.
"""

import json
import argparse
from pathlib import Path
import random

from datasets import load_from_disk
from eval_utils import answer_correct

from prompt_response_token_analyser import tokenizer, DATA_DIR, build_prompt, build_response
from tensor_dataset_builder import MAX_LEN


def num_tokens(text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples_file", type=str, default="../results/dpo_train_samples.jsonl")
    parser.add_argument("--split", type=str, default="train-clean")
    parser.add_argument("--output_file", type=str, default="../results/dpo_pairs.jsonl")
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--chosen", type=str, default="gold", choices=["gold", "onpolicy"])
    parser.add_argument("--max_pairs", type=int, default=None)   # keep at most this many (random, fixed seed)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # 1. Look up each training example by its id
    data = load_from_disk(f"{DATA_DIR}/{args.split}")
    examples_by_id = {example["id"]: example for example in data}
    assert len(examples_by_id) == len(data), "ids are not unique"

    # 2. Read the saved samples
    with open(args.samples_file) as f:
        records = [json.loads(line) for line in f]
    print(f"Read {len(records)} questions from {args.samples_file}")

    # 3. Build one triple per question that has a wrong sample
    triples = []
    no_wrong = 0
    no_right = 0      # new: questions skipped because no sample was right
    too_long = 0

    for record in records:
        wrong_samples = [s for s in record["samples"] if not s["execution_correct"]]
        right_samples = [s for s in record["samples"] if s["execution_correct"]]

        if len(wrong_samples) == 0:
            no_wrong += 1
            continue

        example = examples_by_id[record["id"]]
        prompt = build_prompt(example)
        rejected = wrong_samples[0]["raw_output"] + tokenizer.eos_token   # add the end token back

        if args.chosen == "gold":
            chosen = build_response(example)                              # already ends with the end token
        else:
            # on-policy: the model's own correct sample
            if len(right_samples) == 0:
                no_right += 1
                continue
            # prefer a sample whose written answer is also right; otherwise any sample whose program executes right
            fully_right = [s for s in right_samples if answer_correct(s["pred_answer"], example["exe_ans"])]
            best = fully_right[0] if len(fully_right) > 0 else right_samples[0]
            chosen = best["raw_output"] + tokenizer.eos_token

        # same length rule as SFT: drop, never cut
        prompt_len = num_tokens(prompt)
        if prompt_len + max(num_tokens(chosen), num_tokens(rejected)) > args.max_len:
            too_long += 1
            continue

        triples.append({
            "id": record["id"],
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        })

    print(f"Skipped, all samples right:  {no_wrong}")
    print(f"Skipped, no right sample:    {no_right}")      # new
    print(f"Skipped, longer than {args.max_len}:   {too_long}")
    print(f"Triples written:             {len(triples)}")


    # Optional: keep a random subset, so two pair sets can have the same size
    if args.max_pairs is not None and len(triples) > args.max_pairs:
        keep = sorted(random.Random(args.seed).sample(range(len(triples)), args.max_pairs))
        triples = [triples[i] for i in keep]
        print(f"Subsampled to {len(triples)} triples (seed {args.seed})")

    # 4. Save
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for t in triples:
            f.write(json.dumps(t) + "\n")
    print(f"Saved to {output_path}")

    # 5. Show one triple (only the end of the prompt, it is long)
    t = triples[0]
    print("\n========== EXAMPLE TRIPLE ==========")
    print("prompt (last 200 characters):", repr(t["prompt"][-200:]))
    print("chosen:  ", repr(t["chosen"]))
    print("rejected:", repr(t["rejected"]))