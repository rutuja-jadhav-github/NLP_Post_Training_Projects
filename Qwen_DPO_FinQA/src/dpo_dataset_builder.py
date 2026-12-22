"""
Turn DPO triples (prompt, chosen, rejected) into tensors for training.

Each triple becomes TWO sequences:
  prompt + chosen     (labels = -100 on the prompt part)
  prompt + rejected   (labels = -100 on the prompt part)
Exactly like SFT, but twice: the loss only looks at the response tokens.


SFT picture: one example = one slab, each row of the slab is one token (prompt tokens first, then response tokens), 
and a batch is a stack of 2 or 4 slabs.

DPO uses the same kind of slab. Each triple(example) just makes two of them:

slab 1 = prompt + chosen: the prompt's rows, then the gold response's rows
slab 2 = prompt + rejected: the same prompt's rows, then the wrong sample's rows

Both slabs start with an identical copy of the prompt. Only the last few dozen rows differ. And, as in SFT, labels marks the prompt rows with −100, so only the response rows count.

A batch of 2 triples, A and B, therefore becomes 4 slabs:

Slab	Contents
0	prompt A + chosen A
1	prompt B + chosen B
2	prompt A + rejected A
3	prompt B + rejected B

All 4 are padded to the longest of the four, so they stack into one tensor: [4, length]
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader

from prompt_response_token_analyser import tokenizer


# prompt + response -> input_ids and labels (-100 on the prompt)
def tokenize_pair(prompt, response):
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return input_ids, labels


class DPODataset(Dataset):

    def __init__(self, pairs_file):
        self.examples = []
        with open(pairs_file) as f:
            for line in f:
                t = json.loads(line)
                chosen_ids, chosen_labels = tokenize_pair(t["prompt"], t["chosen"])
                rejected_ids, rejected_labels = tokenize_pair(t["prompt"], t["rejected"])
                self.examples.append((chosen_ids, chosen_labels, rejected_ids, rejected_labels))
        print(f"Loaded {len(self.examples)} triples from {pairs_file}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# Put all chosen sequences first, then all rejected ones, padded to the longest of all of them
# For a batch of B triples this gives 2B rows: rows 0..B-1 = chosen, rows B..2B-1 = rejected
def collate_fn(batch):
    sequences = [(c_ids, c_lab) for c_ids, c_lab, _, _ in batch] + \
                [(r_ids, r_lab) for _, _, r_ids, r_lab in batch]

    max_len_in_batch = max(len(ids) for ids, _ in sequences)

    all_input_ids = []
    all_labels = []
    all_masks = []
    for ids, labels in sequences:
        pad_len = max_len_in_batch - len(ids)
        all_input_ids.append(ids + [tokenizer.pad_token_id] * pad_len)
        all_labels.append(labels + [-100] * pad_len)
        all_masks.append([1] * len(ids) + [0] * pad_len)

    return (
        torch.tensor(all_input_ids),
        torch.tensor(all_masks),
        torch.tensor(all_labels),
    )


def get_dpo_dataloader(pairs_file, batch_size, shuffle):
    dataset = DPODataset(pairs_file)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


if __name__ == "__main__":

    # Check one batch of 2 triples -> 4 rows
    loader = get_dpo_dataloader("../results/dpo_pairs.jsonl", batch_size=2, shuffle=False)
    input_ids, attention_mask, labels = next(iter(loader))
    print("input_ids shape:", input_ids.shape)   # expect [4, length]

    for row, name in [(0, "chosen 0"), (1, "chosen 1"), (2, "rejected 0"), (3, "rejected 1")]:
        response = labels[row][labels[row] != -100]
        print(f"\n{name}: {repr(tokenizer.decode(response))}")