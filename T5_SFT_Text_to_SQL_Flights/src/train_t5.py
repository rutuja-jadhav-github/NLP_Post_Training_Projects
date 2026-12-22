"""Fine-tune T5-small for text-to-SQL, evaluate on dev by executing the generated SQL, and
write test-set predictions.

Run from the project folder, e.g. (the defaults are the final configuration):
    python src/train_t5.py --finetune --experiment_name experiment

The training loop (train_epoch), the outer train/early-stopping loop and the metric helpers are
adapted from the NYU DS-GA 1011 (Fall 2026) course starter code. The data processing, the '<'
placeholder, generation/evaluation (eval_epoch, test_inference), model initialization and
checkpointing are my own.
"""
import os
import argparse
from tqdm import tqdm
from transformers import T5TokenizerFast
import torch
import torch.nn as nn

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint
from load_data import load_t5_data, LT_TOKEN
from utils import build_ground_truth_records, compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

def get_args():
    '''
    Arguments for training. Defaults are the final configuration used for the reported results.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=1,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=20,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=4,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--no_lt_placeholder', action='store_true',
                        help="Ablation: keep '<' in SQL targets instead of the LESSTHAN placeholder")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=64)

    args = parser.parse_args()
    # Placeholder used for '<' in SQL ("<" itself means the placeholder is disabled)
    args.lt_token = "<" if args.no_lt_placeholder else LT_TOKEN
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_dev.pkl')
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader,
                                                                         gt_sql_path, model_sql_path,
                                                                         gt_record_path, model_record_path)
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens
        
def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    '''
    Dev evaluation: (1) teacher-forced cross-entropy loss over non-pad target tokens, and
    (2) greedy generation of every dev query, which is executed on the database and scored.
    Returns dev loss, Record F1, Record EM, SQL EM and the fraction of queries that raised SQL errors.
    '''


    model.eval()

    tokenizer = T5TokenizerFast.from_pretrained(
        "google-t5/t5-small"
    )

    criterion = nn.CrossEntropyLoss()

    total_loss = 0
    total_tokens = 0

    generated_queries = []

    with torch.no_grad():

        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_inputs in tqdm(dev_loader):

            # Move tensors to device
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)
            initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

            # ---------------------------------
            # 1. Calculate validation loss
            # ---------------------------------

            outputs = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input
            )

            logits = outputs.logits

            non_pad = decoder_targets != PAD_IDX

            loss = criterion(
                logits[non_pad],
                decoder_targets[non_pad]
            )

            num_tokens = torch.sum(non_pad).item()

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            # ---------------------------------
            # 2. Generate SQL queries
            # ---------------------------------

            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=initial_decoder_inputs,
                max_length=512,
                num_beams=1
            )

            # Convert generated token IDs into SQL strings
            batch_queries = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False     # keep SQL spacing exactly (e.g. "flight_1 , airport")
            )
            batch_queries = [q.replace(args.lt_token, "<") for q in batch_queries]   # placeholder -> '<'
            generated_queries.extend(batch_queries)

    # Average validation loss per token
    eval_loss = total_loss / max(total_tokens, 1)

    # ---------------------------------
    # 3. Save generated queries and records
    # ---------------------------------

    os.makedirs(os.path.dirname(model_sql_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_record_path), exist_ok=True)

    save_queries_and_records(
        generated_queries,
        model_sql_path,
        model_record_path
    )

    # ---------------------------------
    # 4. Calculate SQL and record metrics
    # ---------------------------------

    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_pth,
        model_sql_path,
        gt_record_path,
        model_record_path
    )

    error_rate = sum(
        1 for msg in error_msgs if msg
    ) / max(len(error_msgs), 1)

    return eval_loss, record_f1, record_em, sql_em, error_rate

        
def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    Generate SQL for the test questions and save the queries and their database records.
    '''

    model.eval()

    tokenizer = T5TokenizerFast.from_pretrained(
        "google-t5/t5-small"
    )

    generated_queries = []

    with torch.no_grad():

        for encoder_input, encoder_mask, initial_decoder_inputs in tqdm(test_loader):

            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            initial_decoder_inputs = initial_decoder_inputs.to(DEVICE)

            # Generate SQL
            generated_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=initial_decoder_inputs,
                max_length=512,
                num_beams=1
            )

            # Decode token IDs into SQL strings
            batch_queries = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False     # keep SQL spacing exactly (e.g. "flight_1 , airport")
            )
            batch_queries = [q.replace(args.lt_token, "<") for q in batch_queries]   # placeholder -> '<'
            generated_queries.extend(batch_queries)

    # Create output directories
    os.makedirs(os.path.dirname(model_sql_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_record_path), exist_ok=True)

    # Save SQL queries and their database records
    save_queries_and_records(
        generated_queries,
        model_sql_path,
        model_record_path
    )


def main():
    # Get key arguments
    args = get_args()

    # Records of the correct dev queries, computed once (needed to score dev predictions)
    build_ground_truth_records('data/dev.sql', 'records/ground_truth_dev.pkl')

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size, args.lt_token)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set
    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader,
                                                                                    gt_sql_path, model_sql_path,
                                                                                    gt_record_path, model_record_path)
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)

if __name__ == "__main__":
    main()
