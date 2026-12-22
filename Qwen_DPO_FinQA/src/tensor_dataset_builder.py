import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk

from prompt_response_token_analyser import tokenizer, DATA_DIR, build_prompt, build_response

MAX_LEN = 3072


# Turn one example into input_ids and labels
# labels = -100 on prompt positions, so the loss is computed on the response only
def tokenize_example(example):
    prompt_ids = tokenizer(build_prompt(example), add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(build_response(example), add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return input_ids, labels


class FinQADataset(Dataset):

    def __init__(self, split_name, max_len=MAX_LEN):
        data = load_from_disk(f"{DATA_DIR}/{split_name}")

        self.examples = []
        dropped = 0
        for example in data:
            input_ids, labels = tokenize_example(example)
            if len(input_ids) > max_len:
                dropped += 1
                continue
            self.examples.append((input_ids, labels))

        print(f"{split_name}: kept {len(self.examples)}, dropped {dropped} (longer than {max_len})")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# Pad a batch to its longest example
# input_ids padded with the pad token, labels padded with -100, attention_mask = 1 for real tokens, 0 for padding
def collate_fn(batch):
    max_len_in_batch = max(len(input_ids) for input_ids, _ in batch)

    all_input_ids = []
    all_labels = []
    all_masks = []

    for input_ids, labels in batch:
        pad_len = max_len_in_batch - len(input_ids)
        all_input_ids.append(input_ids + [tokenizer.pad_token_id] * pad_len)
        all_labels.append(labels + [-100] * pad_len)
        all_masks.append([1] * len(input_ids) + [0] * pad_len)

    return (
        torch.tensor(all_input_ids),
        torch.tensor(all_masks),
        torch.tensor(all_labels),
    )


def get_dataloader(split_name, batch_size, shuffle):
    dataset = FinQADataset(split_name)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


if __name__ == "__main__":

    # 1. Build the training dataloader
    train_loader = get_dataloader("train-clean", batch_size=2, shuffle=False)

    # 2. Look at one batch
    input_ids, attention_mask, labels = next(iter(train_loader))
    print("input_ids shape:     ", input_ids.shape)
    print("attention_mask shape:", attention_mask.shape)
    print("labels shape:        ", labels.shape)

    # 3. Check that only the response is in the loss: decode the label positions that are not -100
    first_labels = labels[0]
    response_positions = first_labels[first_labels != -100]
    print("\nTokens the loss is computed on (example 0):")
    print(tokenizer.decode(response_positions))