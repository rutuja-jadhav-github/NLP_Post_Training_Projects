"""Fine-tune bert-base-cased on IMDB sentiment, evaluate it on clean and typo-corrupted
test reviews, and retrain with typo data augmentation.

Run from the project folder (see run.sh), e.g.:
    python src/main.py --train --eval                        # fine-tune + clean test set
    python src/main.py --eval_transformed                    # same model, typo test set
    python src/main.py --train_augmented --eval_transformed  # augmented model, typo test set
    python src/main.py --eval --model_dir ./out_augmented    # augmented model, clean test set

The data loading, tokenization, evaluation and argument handling are adapted from the
NYU DS-GA 1011 (Fall 2026) course starter code. The training loop, the typo transformation
(typos.py) and the augmented-data pipeline are my own.
"""
import argparse
import os
import random

import datasets
import evaluate
import torch
from datasets import load_dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

from typos import custom_transform

# Set seed
random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

RESULTS_DIR = "results"


# Tokenize the input: every review becomes exactly 512 tokens (truncated or padded)
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)


# Training loop: full fine-tuning of BERT + the new classification head
def do_train(args, model, train_dataloader, save_dir="./out"):
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    num_epochs = args.num_epochs
    num_training_steps = num_epochs * len(train_dataloader)
    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )
    model.train()
    progress_bar = tqdm(range(num_training_steps))

    for epoch in range(num_epochs):

        for batch in train_dataloader:

            # 1. Move batch to GPU (or CPU)
            batch = {k: v.to(device) for k, v in batch.items()}

            # 2. Forward pass
            outputs = model(**batch)

            # 3. Get loss (cross-entropy, computed by the model because the batch contains "labels")
            loss = outputs.loss

            # 4. Backpropagation
            loss.backward()

            # 5. Update model parameters
            optimizer.step()

            # 6. Update learning rate
            lr_scheduler.step()

            # 7. Clear accumulated gradients
            optimizer.zero_grad()

            # 8. Update progress bar
            progress_bar.update(1)

    print("Training completed...")
    print("Saving Model....")
    model.save_pretrained(save_dir)

    return


# Evaluation: accuracy, plus one prediction/label pair per test review written to out_file
def do_eval(eval_dataloader, output_dir, out_file):
    model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    model.to(device)
    model.eval()

    metric = evaluate.load("accuracy")
    out_file = open(out_file, "w")

    for batch in tqdm(eval_dataloader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(**batch)

        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        metric.add_batch(predictions=predictions, references=batch["labels"])

        # write to output file
        for pred, label in zip(predictions, batch["labels"]):
            out_file.write(f"{pred.item()}\n")
            out_file.write(f"{label.item()}\n")
    out_file.close()
    score = metric.compute()

    return score


# Augmented training data: the full training set + 5,000 typo-transformed training reviews
def create_augmented_dataloader(args, dataset):

    # 1. Get the original training dataset
    original_train_dataset = dataset["train"]

    # 2. Randomly select 5,000 training examples
    selected_dataset = original_train_dataset.shuffle(
        seed=42
    ).select(range(5000))

    # 3. Apply the typo transformation
    transformed_dataset = selected_dataset.map(
        custom_transform,
        load_from_cache_file=False
    )

    # 4. Combine original and transformed datasets (25,000 + 5,000 = 30,000)
    augmented_dataset = datasets.concatenate_datasets([
        original_train_dataset,
        transformed_dataset
    ])

    # 5. Tokenize the augmented dataset
    tokenized_dataset = augmented_dataset.map(
        tokenize_function,
        batched=True,
        load_from_cache_file=False
    )

    # 6. Remove raw text
    tokenized_dataset = tokenized_dataset.remove_columns(
        ["text"]
    )

    # 7. Rename label to labels (Hugging Face convention)
    tokenized_dataset = tokenized_dataset.rename_column(
        "label", "labels"
    )

    # 8. Convert dataset columns to PyTorch tensors
    tokenized_dataset.set_format("torch")

    # 9. Create shuffled DataLoader
    train_dataloader = DataLoader(
        tokenized_dataset,
        shuffle=True,
        batch_size=args.batch_size
    )

    return train_dataloader


# Typo-transformed test set (with --debug_transformation: print 5 examples and exit)
def create_transformed_dataloader(args, dataset, debug_transformation):
    if debug_transformation:
        small_dataset = dataset["test"].shuffle(seed=42).select(range(5))
        small_transformed_dataset = small_dataset.map(custom_transform, load_from_cache_file=False)
        for k in range(5):
            print("Original Example ", str(k))
            print(small_dataset[k])
            print("\n")
            print("Transformed Example ", str(k))
            print(small_transformed_dataset[k])
            print('=' * 30)

        exit()

    transformed_dataset = dataset["test"].map(custom_transform, load_from_cache_file=False)
    transformed_tokenized_dataset = transformed_dataset.map(tokenize_function, batched=True, load_from_cache_file=False)
    transformed_tokenized_dataset = transformed_tokenized_dataset.remove_columns(["text"])
    transformed_tokenized_dataset = transformed_tokenized_dataset.rename_column("label", "labels")
    transformed_tokenized_dataset.set_format("torch")

    eval_dataloader = DataLoader(transformed_tokenized_dataset, batch_size=args.batch_size)

    return eval_dataloader


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # Arguments
    parser.add_argument("--train", action="store_true", help="train a model on the training data")
    parser.add_argument("--train_augmented", action="store_true", help="train a model on the augmented training data")
    parser.add_argument("--eval", action="store_true", help="evaluate model on the test set")
    parser.add_argument("--eval_transformed", action="store_true", help="evaluate model on the transformed test set")
    parser.add_argument("--model_dir", type=str, default="./out")
    parser.add_argument("--debug_train", action="store_true",
                        help="use a subset for training to debug the training loop")
    parser.add_argument("--debug_transformation", action="store_true",
                        help="print a few transformed examples for debugging")
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)

    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Device
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

    # Tokenize the dataset
    dataset = load_dataset("imdb")
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # Prepare dataset for use by model
    tokenized_dataset = tokenized_dataset.remove_columns(["text"])
    tokenized_dataset = tokenized_dataset.rename_column("label", "labels")
    tokenized_dataset.set_format("torch")

    small_train_dataset = tokenized_dataset["train"].shuffle(seed=42).select(range(4000))
    small_eval_dataset = tokenized_dataset["test"].shuffle(seed=42).select(range(1000))

    # Create dataloaders for iterating over the dataset
    if args.debug_train:
        train_dataloader = DataLoader(small_train_dataset, shuffle=True, batch_size=args.batch_size)
        eval_dataloader = DataLoader(small_eval_dataset, batch_size=args.batch_size)
        print(f"Debug training...")
        print(f"len(train_dataloader): {len(train_dataloader)}")
        print(f"len(eval_dataloader): {len(eval_dataloader)}")
    else:
        train_dataloader = DataLoader(tokenized_dataset["train"], shuffle=True, batch_size=args.batch_size)
        eval_dataloader = DataLoader(tokenized_dataset["test"], batch_size=args.batch_size)
        print(f"Actual training...")
        print(f"len(train_dataloader): {len(train_dataloader)}")
        print(f"len(eval_dataloader): {len(eval_dataloader)}")

    # Train model on the original training dataset
    if args.train:
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
        model.to(device)
        do_train(args, model, train_dataloader, save_dir="./out")
        # Change eval dir
        args.model_dir = "./out"

    # Train model on the augmented training dataset
    if args.train_augmented:
        train_dataloader = create_augmented_dataloader(args, dataset)
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
        model.to(device)
        do_train(args, model, train_dataloader, save_dir="./out_augmented")
        # Change eval dir
        args.model_dir = "./out_augmented"

    # Evaluate the trained model on the original test dataset
    if args.eval:
        out_file = os.path.basename(os.path.normpath(args.model_dir))
        out_file = os.path.join(RESULTS_DIR, out_file + "_original.txt")
        score = do_eval(eval_dataloader, args.model_dir, out_file)
        print("Score: ", score)

    # Evaluate the trained model on the transformed test dataset
    if args.eval_transformed:
        out_file = os.path.basename(os.path.normpath(args.model_dir))
        out_file = os.path.join(RESULTS_DIR, out_file + "_transformed.txt")
        eval_transformed_dataloader = create_transformed_dataloader(args, dataset, args.debug_transformation)
        score = do_eval(eval_transformed_dataloader, args.model_dir, out_file)
        print("Score: ", score)
