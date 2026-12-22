# BERT sentiment classification: robustness to typos 

Submitted for NYU DS-GA 1011 (Fall 2026) Assignment 4.


Fine-tuning `bert-base-cased` on IMDB movie reviews, measuring how much accuracy drops when the
test reviews contain realistic typos, and recovering part of that drop with typo data augmentation.
Originally built as an assignment for NYU DS-GA 1011 (Natural Language Processing), Fall 2026.

## Results

Accuracy on the 25,000-review IMDB test set:

| Model | Clean test set | Typo test set |
|---|---|---|
| Fine-tuned on original training data | **93.12%** | 88.75% |
| Fine-tuned on augmented training data | 92.80% | **90.80%** |

- Typos reduce accuracy by **4.37 points** (93.12 → 88.75).
- Augmentation recovers **2.05 points** on typo text (88.75 → 90.80) at a cost of **0.32 points** on clean text (93.12 → 92.80).
- A lighter typo rate (10% of words instead of 30%) reduced accuracy by only 1.10 points.

Each file in `results/` holds one prediction and one true label per test review (alternating lines).

## Method

**Fine-tuning.** `bert-base-cased` with a new 2-class head (Linear 768 → 2 on the pooled `[CLS]`
vector). All ~108M parameters are trained: 25,000 reviews, 3 epochs, batch size 8, AdamW
(lr 5e-5), linear learning-rate decay, reviews truncated or padded to 512 tokens.

**Typo transformation** (`src/typos.py`). Each alphabetic word longer than 3 letters is selected
with probability 0.30 and gets one typo, chosen at random: insert (duplicate a letter), delete,
swap two adjacent letters, or substitute a neighbouring key on a QWERTY keyboard. Punctuation,
capitalisation and labels are unchanged, and a fixed random seed makes the typos reproducible.
Example: "loved" → "lvoed".

**Augmentation.** 5,000 randomly chosen training reviews are transformed and added to the full
training set (30,000 reviews in total), and a fresh `bert-base-cased` is fine-tuned on it.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate     # Python ≤ 3.11 is required for torch 2.1.2
pip install -r requirements.txt

bash run.sh preview     # print 5 clean/typo example pairs (CPU is fine)
bash run.sh baseline    # fine-tune + evaluate on clean and typo test sets (GPU)
bash run.sh augmented   # augmented training + both evaluations (GPU)
```

IMDB and `bert-base-cased` are downloaded automatically from the Hugging Face Hub. Trained models
are saved to `out/` and `out_augmented/` (not included in this repository).
Trained on a single NVIDIA RTX 4090: about 16 minutes (baseline) and 19 minutes (augmented).

## Project structure

```
src/main.py     data loading, training loop, augmentation pipeline, evaluation
src/typos.py    typo transformation
results/        prediction files for the four evaluations
run.sh          commands for each experiment
```

## Credits

The data loading, tokenization, evaluation and argument handling are adapted from the
NYU DS-GA 1011 (Fall 2026) course starter code. The training loop, the typo transformation
and the augmented-data pipeline are my own.
