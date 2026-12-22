"""
DPO training: start from the SFT model and teach it to prefer the gold answer (chosen)
over its own wrong answer (rejected), for each training question.

Two copies of the SFT model are loaded:
  policy    = the model being trained
  reference = a frozen copy, so we can measure how far the policy has moved from where it started
"""

import json
from pathlib import Path
import random
import argparse
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, get_scheduler

from prompt_response_token_analyser import tokenizer
from dpo_dataset_builder import get_dpo_dataloader

random.seed(0)
torch.manual_seed(0)

# Pick the device: NVIDIA GPU (HPC) > Apple GPU (Mac) > CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

use_bf16 = device.type == "cuda"


# Log-probability of each slab's response: sum of log p(token) over the response rows only
# Returns one number per slab (2B numbers for B triples)
def response_logprobs(model, input_ids, attention_mask, labels):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits   # [2B, length, vocab]

    # the output at position t predicts the token at position t+1
    logits = logits[:, :-1, :]
    targets = labels[:, 1:]

    sequence_logprobs = []
    for row in range(targets.shape[0]):
        response_rows = targets[row] != -100                            # only the response tokens
        row_logits = logits[row][response_rows].float()                 # [num response tokens, vocab]
        row_log_probs = F.log_softmax(row_logits, dim=-1)
        token_ids = targets[row][response_rows]
        token_logprobs = row_log_probs.gather(1, token_ids.unsqueeze(1)).squeeze(1)
        sequence_logprobs.append(token_logprobs.sum())

    return torch.stack(sequence_logprobs)


# DPO loss for a batch of B triples
# First B numbers = chosen slabs, last B numbers = rejected slabs
def dpo_loss(policy_logprobs, reference_logprobs, beta):
    B = policy_logprobs.shape[0] // 2
    policy_chosen, policy_rejected = policy_logprobs[:B], policy_logprobs[B:]
    ref_chosen, ref_rejected = reference_logprobs[:B], reference_logprobs[B:]

    # how much more likely each response has become, compared with the SFT starting point
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)

    loss = -F.logsigmoid(chosen_reward - rejected_reward).mean()
    return loss, chosen_reward, rejected_reward, policy_chosen, policy_rejected


# Check dpo_loss with made-up numbers (no model needed)
def test_loss():
    beta = 0.1

    # 1. policy = reference (start of training): loss must be log(2) = 0.6931
    same = torch.tensor([-10.0, -12.0, -20.0, -25.0])
    loss, _, _, _, _ = dpo_loss(same, same, beta)
    print(f"policy = reference:            loss = {loss.item():.4f}  (expect 0.6931)")

    # 2. chosen became more likely, rejected less likely: loss must go DOWN
    reference = torch.tensor([-10.0, -12.0, -20.0, -25.0])
    better = torch.tensor([-8.0, -10.0, -24.0, -29.0])
    loss, cr, rr, _, _ = dpo_loss(better, reference, beta)
    print(f"chosen up, rejected down:      loss = {loss.item():.4f}  (expect below 0.6931)")
    print(f"   chosen rewards {cr.tolist()}, rejected rewards {rr.tolist()}")

    # 3. the opposite: loss must go UP
    worse = torch.tensor([-12.0, -14.0, -16.0, -21.0])
    loss, _, _, _, _ = dpo_loss(worse, reference, beta)
    print(f"chosen down, rejected up:      loss = {loss.item():.4f}  (expect above 0.6931)")


# Core training function
def do_train(args, policy, reference, train_loader):
    optimizer = AdamW(policy.parameters(), lr=args.learning_rate)

    num_batches_per_epoch = len(train_loader)
    if args.max_train_batches is not None:
        num_batches_per_epoch = min(num_batches_per_epoch, args.max_train_batches)
    num_training_steps = args.num_epochs * num_batches_per_epoch

    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )

    # training log: one line per step, written as it happens (kept even if the run stops early)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w")

    policy.train()
    progress_bar = tqdm(range(num_training_steps))
    step = 0

    for epoch in range(args.num_epochs):

        for batch_idx, (input_ids, attention_mask, labels) in enumerate(train_loader):

            # stop early for a quick test run
            if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                break

            # 1. Move batch to GPU (or CPU)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            # 2. Forward pass: log-probability of each response under the policy (with gradients)
            policy_logprobs = response_logprobs(policy, input_ids, attention_mask, labels)

            # 3. Same under the frozen reference (no gradients)
            with torch.no_grad():
                reference_logprobs = response_logprobs(reference, input_ids, attention_mask, labels)

            # 4. DPO loss
            loss, chosen_reward, rejected_reward, policy_chosen, policy_rejected = dpo_loss(
                policy_logprobs, reference_logprobs, args.beta
            )

            # 5. Backpropagation
            loss.backward()

            # 6. Update model parameters
            optimizer.step()

            # 7. Update learning rate
            lr_scheduler.step()

            # 8. Clear gradients (every batch, no accumulation)
            optimizer.zero_grad()

            # 9. Log this step (for the training-dynamics plots)
            reward_accuracy = (chosen_reward > rejected_reward).float().mean().item()
            log_file.write(json.dumps({
                "step": step,
                "loss": loss.item(),
                "reward_accuracy": reward_accuracy,
                "chosen_reward": chosen_reward.mean().item(),
                "rejected_reward": rejected_reward.mean().item(),
                "policy_chosen_logprob": policy_chosen.mean().item(),
                "policy_rejected_logprob": policy_rejected.mean().item(),
            }) + "\n")
            log_file.flush()

            # 10. Save a copy every save_every steps (insurance if the session ends)
            if (step + 1) % args.save_every == 0:
                policy.save_pretrained(args.save_dir)
                tokenizer.save_pretrained(args.save_dir)

            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.item(), acc=reward_accuracy)
            step += 1

    log_file.close()

    print(f"Training completed. Saving model to {args.save_dir}")
    policy.save_pretrained(args.save_dir)
    tokenizer.save_pretrained(args.save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_model_dir", type=str, default="../saved_models/sft")
    parser.add_argument("--pairs_file", type=str, default="../results/dpo_pairs.jsonl")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=5e-7)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)               # triples per batch (= 2 slabs each)
    parser.add_argument("--max_train_batches", type=int, default=None)     # e.g. 5 for a quick test
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--save_dir", type=str, default="../saved_models/dpo")
    parser.add_argument("--log_file", type=str, default="../results/dpo_train_log.jsonl")
    parser.add_argument("--test_loss", action="store_true")
    args = parser.parse_args()

    if args.test_loss:
        test_loss()
        exit()

    print(f"Device: {device}, bf16: {use_bf16}")

    # Data
    train_loader = get_dpo_dataloader(args.pairs_file, batch_size=args.batch_size, shuffle=True)

    # Policy: the model we train (starts as the SFT model)
    policy = AutoModelForCausalLM.from_pretrained(args.sft_model_dir)
    policy.to(device)

    # Reference: a frozen copy of the SFT model
    reference = AutoModelForCausalLM.from_pretrained(args.sft_model_dir)
    reference.to(device)
    reference.eval()
    reference.requires_grad_(False)

    do_train(args, policy, reference, train_loader)