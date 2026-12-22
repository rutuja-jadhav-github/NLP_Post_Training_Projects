"""Data loading for T5 text-to-SQL: tokenization, the '<' placeholder, and dynamic-padding batches."""
import os

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import T5TokenizerFast

PAD_IDX = 0

# T5's vocabulary has no token for '<' (it becomes <unk> and is deleted on decoding, so
# '<=' silently turns into '='). SQL targets use this placeholder word instead, and generated
# queries are mapped back with .replace(LT_TOKEN, "<") before they are run.
LT_TOKEN = "LESSTHAN"


class T5Dataset(Dataset):

    def __init__(self, data_folder, split, lt_token=LT_TOKEN):
        '''
        Tokenizes one split ("train", "dev" or "test") with the google-t5/t5-small tokenizer.
        Train/dev items:  (encoder_ids, decoder_inputs, decoder_targets, initial_decoder_input)
        Test items:       (encoder_ids, initial_decoder_input)   -- no SQL available
        lt_token: replacement for '<' in SQL targets ("<" disables the placeholder).
        '''

        self.tokenizer = T5TokenizerFast.from_pretrained(
            "google-t5/t5-small"
        )

        self.split = split
        self.lt_token = lt_token

        self.data = self.process_data(
            data_folder,
            split,
            self.tokenizer
        )

    def process_data(self, data_folder, split, tokenizer):

        # Read natural language inputs
        nl_path = os.path.join(data_folder, f"{split}.nl")
        nl_lines = load_lines(nl_path)

        # Test set has no ground-truth SQL
        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            sql_lines = load_lines(sql_path)

            assert len(nl_lines) == len(sql_lines)

        processed_data = []

        for i, nl in enumerate(nl_lines):

            # 1. Tokenize encoder input (the tokenizer appends </s>)
            encoder_ids = tokenizer.encode(
                nl,
                add_special_tokens=True
            )

            # T5 uses the PAD token as its decoder start token
            initial_decoder_input = [tokenizer.pad_token_id]

            if split == "test":

                processed_data.append((
                    torch.tensor(encoder_ids, dtype=torch.long),
                    torch.tensor(initial_decoder_input, dtype=torch.long)
                ))

            else:

                sql = sql_lines[i]
                sql = sql.replace("<", self.lt_token)  # '<' -> placeholder before tokenizing

                # 2. Tokenize SQL target (ends with </s>)
                decoder_targets = tokenizer.encode(
                    sql,
                    add_special_tokens=True
                )

                # 3. Shift right to create decoder inputs (teacher forcing)
                decoder_inputs = (
                    [tokenizer.pad_token_id]
                    + decoder_targets[:-1]
                )

                processed_data.append((
                    torch.tensor(encoder_ids, dtype=torch.long),
                    torch.tensor(decoder_inputs, dtype=torch.long),
                    torch.tensor(decoder_targets, dtype=torch.long),
                    torch.tensor(initial_decoder_input, dtype=torch.long)
                ))

        return processed_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def normal_collate_fn(batch):
    '''
    Dynamic padding for training and dev batches. Returns
        encoder_ids (B x T), encoder_mask (B x T), decoder_inputs (B x T'),
        decoder_targets (B x T'), initial_decoder_inputs (B x 1, used for generation).
    '''

    encoder_inputs = [item[0] for item in batch]
    decoder_inputs = [item[1] for item in batch]
    decoder_targets = [item[2] for item in batch]
    initial_decoder_inputs = [item[3] for item in batch]

    # Pad encoder inputs
    encoder_ids = pad_sequence(
        encoder_inputs,
        batch_first=True,
        padding_value=PAD_IDX
    )

    # Create encoder attention mask
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # Pad decoder inputs
    decoder_inputs = pad_sequence(
        decoder_inputs,
        batch_first=True,
        padding_value=PAD_IDX
    )

    # Pad decoder targets
    decoder_targets = pad_sequence(
        decoder_targets,
        batch_first=True,
        padding_value=PAD_IDX
    )

    # All examples start decoding with the PAD token
    initial_decoder_inputs = torch.stack(
        initial_decoder_inputs
    )

    return (
        encoder_ids,
        encoder_mask,
        decoder_inputs,
        decoder_targets,
        initial_decoder_inputs
    )


def test_collate_fn(batch):
    '''
    Dynamic padding for test batches (no SQL). Returns
        encoder_ids (B x T), encoder_mask (B x T), initial_decoder_inputs (B x 1).
    '''

    encoder_inputs = [item[0] for item in batch]
    initial_decoder_inputs = [item[1] for item in batch]

    encoder_ids = pad_sequence(
        encoder_inputs,
        batch_first=True,
        padding_value=PAD_IDX
    )

    encoder_mask = (encoder_ids != PAD_IDX).long()

    initial_decoder_inputs = torch.stack(
        initial_decoder_inputs
    )

    return (
        encoder_ids,
        encoder_mask,
        initial_decoder_inputs
    )


def get_dataloader(batch_size, split, lt_token=LT_TOKEN):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, lt_token)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size, lt_token=LT_TOKEN):
    train_loader = get_dataloader(batch_size, "train", lt_token)
    dev_loader = get_dataloader(test_batch_size, "dev", lt_token)
    test_loader = get_dataloader(test_batch_size, "test", lt_token)

    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines
