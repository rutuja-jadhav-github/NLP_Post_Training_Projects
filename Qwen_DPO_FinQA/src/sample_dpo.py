"""
Collect the trained model's own answers to training questions, and mark which ones are wrong.

For each question, the model writes several different answers. We run the calculation in each
answer and check whether it gives the correct number. The wrong ones will later be used to teach
the model which answers to avoid.

Every answer, and whether it was right or wrong, is saved to a file.

By default this uses 100 random training questions as a small test run.
Use --num_questions -1 to use all training questions.
"""

import json
import argparse
from pathlib import Path

import torch
from tqdm.auto import tqdm
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompt_response_token_analyser import DATA_DIR, build_prompt
from eval_utils import device, generate, parse_output, execution_correct


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="../saved_models/sft")
    parser.add_argument("--split", type=str, default="train-clean")
    parser.add_argument("--num_questions", type=int, default=100)     # pilot size; use -1 for all
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_file", type=str, default="../results/dpo_pilot_samples.jsonl")
    args = parser.parse_args()

    torch.manual_seed(args.seed)   # same seed -> same samples, so the run can be repeated

    print(f"Device: {device}")
    print(f"Loading model from: {args.model_dir}")

    # 1. Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=model_dtype)
    model.to(device)
    model.eval()

    # 2. Pick random training questions (shuffle with a fixed seed, then take the first N)
    data = load_from_disk(f"{DATA_DIR}/{args.split}")
    data = data.shuffle(seed=args.seed, keep_in_memory=True)
    if args.num_questions != -1:
        data = data.select(range(min(args.num_questions, len(data))))
    print(f"Sampling {args.num_samples} answers for each of {len(data)} questions from {args.split}")

    # 3. Sample, parse and score by execution

    # 3. Sample, parse and score by execution (each question is written as soon as it is done)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_f = open(output_path, "w")

    records = []

    for example in tqdm(data):

   
        prompt = build_prompt(example)
        outputs = generate(model, tokenizer, prompt, do_sample=True, top_p=args.top_p,
                           temperature=args.temperature, num_samples=args.num_samples)

        samples = []
        for output in outputs:
            pred_program, pred_answer = parse_output(output)
            samples.append({
                "raw_output": output,
                "pred_program": pred_program,
                "pred_answer": pred_answer,
                "execution_correct": execution_correct(pred_program, example),
            })

        records.append({
            "id": example["id"],
            "question": example["question"],
            "gold_program": example["program"],
            "gold_answer": example["exe_ans"],
            "samples": samples,
        })
        out_f.write(json.dumps(records[-1]) + "\n")
        out_f.flush()

    # 4. Pilot counts: how many wrong samples (= future rejected answers) did we get?
    num_questions = len(records)
    total_samples = sum(len(r["samples"]) for r in records)
    wrong_samples = sum(not s["execution_correct"] for r in records for s in r["samples"])

    wrong_per_question = [sum(not s["execution_correct"] for s in r["samples"]) for r in records]
    questions_with_wrong = sum(w > 0 for w in wrong_per_question)
    all_right = sum(w == 0 for w in wrong_per_question)
    all_wrong = sum(w == args.num_samples for w in wrong_per_question)

    print(f"\nTotal samples:                         {total_samples}")
    print(f"Wrong samples (execution):             {wrong_samples} ({wrong_samples / total_samples:.1%})")
    print(f"\nQuestions with at least 1 wrong sample: {questions_with_wrong} / {num_questions}")
    print(f"Questions with all samples right:       {all_right}")
    print(f"Questions with all samples wrong:       {all_wrong}")

    # 5. Save all samples, one question per line

    # 5. All samples were saved during the loop
    out_f.close()
    print(f"\nSaved samples to {output_path}")
   