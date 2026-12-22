import os
import random
import argparse
import torch
from torch.optim import AdamW
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, get_scheduler

from prompt_response_token_analyser import MODEL_NAME, tokenizer
from tensor_dataset_builder import get_dataloader

# NOTE (to check with prof.): did not use gradient accumulation as taught in class.
# Gradients are zeroed after every batch. 
# BUT, If memory limits the batch size, could
# accumulation (step + zero_grad every K batches, loss divided by K) be an option?

random.seed(0)
torch.manual_seed(0)

# Pick the device: NVIDIA GPU (HPC) > Apple GPU (Mac) > CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# bf16 mixed precision only on the HPC GPU, to save memory
use_bf16 = device.type == "cuda"


# Average loss over the validation set
def do_eval(model, val_loader):
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in tqdm(val_loader):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            total_loss += outputs.loss.item()
            num_batches += 1

    model.train()
    return total_loss / num_batches


# Core training function
def do_train(args, model, train_loader, val_loader):
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)

    num_batches_per_epoch = len(train_loader)
    if args.max_train_batches is not None:
        num_batches_per_epoch = min(num_batches_per_epoch, args.max_train_batches)
    num_training_steps = args.num_epochs * num_batches_per_epoch

    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )

    model.train()
    progress_bar = tqdm(range(num_training_steps))
    best_val_loss = float("inf")

    for epoch in range(args.num_epochs):

        for batch_idx, (input_ids, attention_mask, labels) in enumerate(train_loader):

            # stop early for a quick test run
            if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                break

            # 1. Move batch to GPU (or CPU)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            # 2. Forward pass (the model shifts labels by one and skips -100 positions)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            # 3. Get loss (cross-entropy on response tokens only)
            loss = outputs.loss

            # 4. Backpropagation
            loss.backward()

            # 5. Update model parameters
            optimizer.step()

            # 6. Update learning rate
            lr_scheduler.step()

            # 7. Clear gradients (every batch, no accumulation)
            optimizer.zero_grad()

            # 8. Update progress bar
            progress_bar.update(1)
            progress_bar.set_postfix(loss=loss.item())

        # End of epoch: validation loss, save if best
        val_loss = do_eval(model, val_loader)
        print(f"Epoch {epoch}: validation loss = {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New best model, saving to {args.save_dir}")
            model.save_pretrained(args.save_dir)
            tokenizer.save_pretrained(args.save_dir)

    print("Training completed...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_train_batches", type=int, default=None)   # e.g. 10 for a quick test
    parser.add_argument("--save_dir", type=str, default="../saved_models/sft")
    parser.add_argument("--train_split", type=str, default="train-clean")   # e.g. train-A for experiment 2
    args = parser.parse_args()

    print(f"Device: {device}, bf16: {use_bf16}")

    # Data
    train_loader = get_dataloader(args.train_split, batch_size=args.batch_size, shuffle=True)
    print(f"Training on: {args.train_split} ({len(train_loader)} batches per epoch)")
    val_loader = get_dataloader("val-clean", batch_size=args.batch_size, shuffle=False)

    # Model (full fine-tuning, all weights trained)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.to(device)

    do_train(args, model, train_loader, val_loader)