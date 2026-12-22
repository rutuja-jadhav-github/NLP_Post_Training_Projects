"""
Estimate KL(policy || reference) for a trained model.

For each prompt:
  1. the POLICY writes its own answer (plain sampling: temperature 1, no top-p, no top-k)
  2. that answer is scored under BOTH models with teacher forcing
     (sum of log-probabilities of the answer tokens only)
  3. difference = log pi(y|x) - log pi_ref(y|x)

KL estimate = mean of the differences (in nats); standard error = std / sqrt(N).
Sanity check: run with the same model as --policy_dir and --ref_dir -> every difference is 0.
"""

import json
import math
import argparse
from pathlib import Path

import torch
from tqdm.auto import tqdm
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompt_response_token_analyser import DATA_DIR, build_prompt
from eval_utils import device


def load_model(model_dir):
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=model_dtype)
    model.to(device)
    model.eval()
    return model


# Sum of log-probabilities of the response tokens, given the prompt (teacher forcing)
def response_logprob(model, prompt_ids, response_ids):
    input_ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0)
    P = prompt_ids.shape[0]
    T = response_ids.shape[0]
    logits = model(input_ids=input_ids).logits[0]
    # the logit at position i predicts token i + 1
    response_logits = logits[P - 1 : P + T - 1].float()
    logprobs = torch.log_softmax(response_logits, dim=-1)
    token_logprobs = logprobs.gather(1, response_ids.unsqueeze(1)).squeeze(1)
    return token_logprobs.sum().item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_dir", type=str, required=True)
    parser.add_argument("--ref_dir", type=str, default="../saved_models/sft_A")
    parser.add_argument("--split", type=str, default="val-clean")
    parser.add_argument("--num_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_file", type=str, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    print(f"Device: {device}\nPolicy:    {args.policy_dir}\nReference: {args.ref_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.policy_dir)
    policy = load_model(args.policy_dir)
    ref = load_model(args.ref_dir)

    data = load_from_disk(f"{DATA_DIR}/{args.split}")
    if args.num_examples is not None:
        data = data.select(range(min(args.num_examples, len(data))))
    print(f"Estimating KL on {len(data)} prompts from {args.split}")

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    diffs, hit_limit = [], 0
    with open(output_path, "w") as f, torch.no_grad():
        for example in tqdm(data):
            prompt = build_prompt(example)
            prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(device)

            # the policy writes its own answer: plain sampling (top_k=0, top_p=1.0 switch off Qwen's filters)
            output_ids = policy.generate(
                input_ids=prompt_ids.unsqueeze(0),
                attention_mask=torch.ones_like(prompt_ids).unsqueeze(0),
                do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
            response_ids = output_ids[0, prompt_ids.shape[0]:]
            stopped = response_ids.shape[0] > 0 and response_ids[-1].item() == tokenizer.eos_token_id
            hit_limit += 0 if stopped else 1

            logp_policy = response_logprob(policy, prompt_ids, response_ids)
            logp_ref = response_logprob(ref, prompt_ids, response_ids)
            diff = logp_policy - logp_ref
            diffs.append(diff)

            f.write(json.dumps({"id": example["id"],
                                "response": tokenizer.decode(response_ids, skip_special_tokens=True),
                                "num_tokens": response_ids.shape[0], "stopped": stopped,
                                "logp_policy": logp_policy, "logp_ref": logp_ref, "diff": diff}) + "\n")
            f.flush()

    n = len(diffs)
    mean = sum(diffs) / n
    std = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    print(f"\nKL(policy || ref) estimate: {mean:.4f} nats   (std {std:.4f}, standard error {std / math.sqrt(n):.4f}, N = {n})")
    print(f"Answers that hit the {args.max_new_tokens}-token limit: {hit_limit}/{n}")
    print(f"Saved per-prompt results to {output_path}")
