import json
import argparse
from pathlib import Path

import torch
from tqdm.auto import tqdm
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompt_response_token_analyser import DATA_DIR, build_prompt, build_instruct_prompt
from eval_utils import device, generate, parse_output, answer_correct, program_correct, execution_correct

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="../saved_models/sft")
    parser.add_argument("--split", type=str, default="val-clean")
    parser.add_argument("--num_examples", type=int, default=None)   # e.g. 5 for a quick test
    parser.add_argument("--output_file", type=str, default="../results/sft_val_predictions.jsonl")
    parser.add_argument("--prompt_style", type=str, default="plain",
                        choices=["plain", "instruct"])   # instruct = zero-shot baseline for the untuned model
    args = parser.parse_args()

    print(f"Device: {device}")
    print(f"Loading model from: {args.model_dir}")

    # 1. Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=model_dtype)
    model.to(device)
    model.eval()

    # 2. Load the data (optionally only the first few examples)
    data = load_from_disk(f"{DATA_DIR}/{args.split}")
    if args.num_examples is not None:
        data = data.select(range(min(args.num_examples, len(data))))
    print(f"Evaluating on {len(data)} examples from {args.split}")

    # 3. Generate, parse and score each example
    results = []
    for example in tqdm(data):

        if args.prompt_style == "instruct":
            prompt = build_instruct_prompt(example, tokenizer)
        else:
            prompt = build_prompt(example)


        output = generate(model, tokenizer, prompt)[0]
        pred_program, pred_answer = parse_output(output)

        results.append({
            "id": example["id"],
            "question": example["question"],
            "gold_program": example["program"],
            "gold_answer": example["exe_ans"],
            "pred_program": pred_program,
            "pred_answer": pred_answer,
            "raw_output": output,
            "answer_correct": answer_correct(pred_answer, example["exe_ans"]),
            "program_correct": program_correct(pred_program, example["program"]),
            "execution_correct": execution_correct(pred_program, example),
        })

    # 4. Accuracy
    n = len(results)
    answer_acc = sum(r["answer_correct"] for r in results) / n
    program_acc = sum(r["program_correct"] for r in results) / n
    execution_acc = sum(r["execution_correct"] for r in results) / n
    # right calculation, but the written answer was a wrong guess/prediction over vocabulary
    guessed_wrong = sum(r["execution_correct"] and not r["answer_correct"] for r in results)

    both = sum(r["answer_correct"] and r["program_correct"] for r in results)
    answer_only = sum(r["answer_correct"] and not r["program_correct"] for r in results)
    program_only = sum(r["program_correct"] and not r["answer_correct"] for r in results)
    neither = sum(not r["answer_correct"] and not r["program_correct"] for r in results)

    print(f"Prompt style: {args.prompt_style}")

    print(f"\nAnswer accuracy:    {answer_acc:.4f}")
    print(f"Program accuracy:   {program_acc:.4f}")
    print(f"Execution accuracy: {execution_acc:.4f}")
    
    print(f"\nBoth correct:                        {both}")
    print(f"Answer correct, program wrong:       {answer_only}")
    print(f"Program correct, answer wrong:       {program_only}")
    print(f"Neither correct:                     {neither}")
    print(f"\nProgram would have calculated the right answer, but written answer is wrong: {guessed_wrong}")

    # 5. Save every prediction, one JSON object per line
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved predictions to {output_path}")