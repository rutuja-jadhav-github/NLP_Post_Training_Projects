"""
Exact McNemar test: compare two models evaluated on the same questions.

For each question, both models are either right or wrong. Only the questions
where they disagree matter:
    b = model 1 right, model 2 wrong   ("fixed" if model 1 is the new model)
    c = model 1 wrong, model 2 right   ("broke")
If the two models were equally accurate, each disagreement would go either way
with probability 0.5. The exact two-sided p-value is the chance of a split at
least as uneven as the observed one under that assumption.

Usage (from src/):
    python mcnemar.py --new ../results/dpo_B_lr1e-6_val_predictions.jsonl \
                      --base ../results/sftA_val_predictions.jsonl
"""
import argparse
import json
from math import comb


def load(path, metric):
    """Return {question id: True/False} for the chosen metric."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: bool(r[metric]) for r in rows}


def exact_mcnemar_p(b, c):
    """Two-sided exact p-value: binomial test of b out of n = b + c with p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(new_path, base_path, metric):
    new, base = load(new_path, metric), load(base_path, metric)
    if new.keys() != base.keys():
        raise ValueError(f"The two files cover different questions "
                         f"({len(new)} vs {len(base)}); they must be on the same split.")

    both_right = sum(new[q] and base[q] for q in new)
    fixed = sum(new[q] and not base[q] for q in new)        # b
    broke = sum(base[q] and not new[q] for q in new)        # c
    both_wrong = sum(not new[q] and not base[q] for q in new)
    p = exact_mcnemar_p(fixed, broke)

    print(f"\n=== {metric} ({len(new)} questions) ===")
    print(f"                    base right   base wrong")
    print(f"  new right         {both_right:10d}   {fixed:10d}")
    print(f"  new wrong         {broke:10d}   {both_wrong:10d}")
    print(f"  Accuracy: new {100 * sum(new.values()) / len(new):.1f}%, "
          f"base {100 * sum(base.values()) / len(base):.1f}%")
    print(f"  Fixed / broke: {fixed} / {broke}  (net {fixed - broke:+d}),  exact p = {p:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", required=True, help="predictions of the model being tested (e.g. a DPO model)")
    parser.add_argument("--base", required=True, help="predictions of the model it is compared with (e.g. SFT_A)")
    parser.add_argument("--metrics", nargs="+", default=["program_correct", "execution_correct"],
                        choices=["program_correct", "execution_correct", "answer_correct"])
    args = parser.parse_args()

    for metric in args.metrics:
        compare(args.new, args.base, metric)
