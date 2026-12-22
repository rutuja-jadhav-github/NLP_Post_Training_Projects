# Can DPO Improve Numerical Reasoning over SFT?

*Learning from the model's own right and wrong sampled answers in financial question answering*

Final project for DS-GA 1011 (Natural Language Processing), NYU, Fall 2026.

## Overview

This project fine-tunes **Qwen3-0.6B** on **FinQA**, a dataset of questions about financial reports, where the model writes a short program (e.g. `divide(59.1, 98.0)`) that computes the answer.

1. **SFT:** the model is trained on half of the training set (half A) to write the correct programs.
2. **DPO:** the SFT model then answers training questions several times, and its own correct and incorrect answers become preference pairs. DPO is run twice:
   - on pairs from **half A**, questions the SFT model has already seen;
   - on pairs from **half B**, questions it has never seen.
3. **Evaluation:** all models are compared on the validation and test sets (program, execution and answer accuracy, with McNemar's test), plus how far each DPO model drifts from the SFT model (KL divergence).

**Full report (PDF):** [[https://rutuja-jadhav-github.github.io/NLP_Post_Training_Projects/Qwen_DPO_FinQA/rdj2033_Rutuja_NLP_Final_Fall2026.pdf]

## Repository structure

```
Qwen_DPO_FinQA/
├── cleaned-data/      # cleaned FinQA splits (train-A, train-B, val-clean, test-clean, ...)
├── src/               # all training, sampling and evaluation scripts
├── results/           # predictions, DPO pairs, training logs, KL results
├── logs/              # console output of each run
├── finqa-explore-and-clean.ipynb   # data exploration and cleaning
└── requirements.txt
```

## Trained models (Hugging Face)

| Model | Link |
|---|---|
| SFT_A (baseline) | [qwen3-0.6b-finqa-exp2-sft-A](https://huggingface.co/Rutuja-cds/qwen3-0.6b-finqa-exp2-sft-A) |
| DPO_A, lr 1e-6 (seen pairs) | [qwen3-0.6b-finqa-exp2-dpo-A-lr1e-6](https://huggingface.co/Rutuja-cds/qwen3-0.6b-finqa-exp2-dpo-A-lr1e-6) |
| DPO_A, lr 2e-6 (seen pairs) | [qwen3-0.6b-finqa-exp2-dpo-A-lr2e-6](https://huggingface.co/Rutuja-cds/qwen3-0.6b-finqa-exp2-dpo-A-lr2e-6) |
| DPO_B, lr 1e-6 (unseen pairs) | [qwen3-0.6b-finqa-exp2-dpo-B-lr1e-6](https://huggingface.co/Rutuja-cds/qwen3-0.6b-finqa-exp2-dpo-B-lr1e-6) |
| DPO_B, lr 2e-6 (unseen pairs) | [qwen3-0.6b-finqa-exp2-dpo-B-lr2e-6](https://huggingface.co/Rutuja-cds/qwen3-0.6b-finqa-exp2-dpo-B-lr2e-6) |

## How to reproduce

### 1. Set up

A GPU is needed for training (the runs in the report used one NVIDIA A100 80 GB).

```bash
git clone https://github.com/rutuja-d-jadhav/NLP-Post-Training-Projects-Rutuja.git
cd NLP-Post-Training-Projects-Rutuja/Qwen_DPO_FinQA
python -m venv DPO_env
source DPO_env/bin/activate
pip install -r requirements.txt
cd src
```

All commands below are run from `src/`. The cleaned data is already in `cleaned-data/`.

### 2. Split the training set into halves A and B

```bash
python make_split.py --source_split train-clean --seed 42
```

This creates `cleaned-data/train-A` and `cleaned-data/train-B` (2,799 questions each). They are already included in the repo, so this step is optional.

### 3. Train SFT on half A

```bash
python train_sft.py --train_split train-A --learning_rate 1e-5 --num_epochs 2 --batch_size 2 \
    --save_dir ../saved_models/sft_A
```

### 4. Sample answers and build DPO pairs

Sample 4 answers per question from SFT_A on both halves:

```bash
python sample_dpo.py --model_dir ../saved_models/sft_A --split train-A --num_questions -1 \
    --output_file ../results/dpo_samples_A.jsonl
python sample_dpo.py --model_dir ../saved_models/sft_A --split train-B --num_questions -1 \
    --output_file ../results/dpo_samples_B.jsonl
```

Turn the samples into chosen/rejected pairs. Half A gives more pairs, so it is randomly cut down to the same number as half B (1,066):

```bash
python build_dpo_pairs.py --samples_file ../results/dpo_samples_A.jsonl --split train-A --chosen onpolicy \
    --max_pairs 1066 --seed 0 --output_file ../results/dpo_pairs_A.jsonl
python build_dpo_pairs.py --samples_file ../results/dpo_samples_B.jsonl --split train-B --chosen onpolicy \
    --output_file ../results/dpo_pairs_B.jsonl
```

### 5. Train DPO

Run once per pair set (`A`, `B`) and learning rate (`1e-6`, `2e-6`). For example, pairs A at lr 1e-6:

```bash
python train_dpo.py --sft_model_dir ../saved_models/sft_A --pairs_file ../results/dpo_pairs_A.jsonl \
    --learning_rate 1e-6 --beta 0.1 --num_epochs 1 --batch_size 1 \
    --save_dir ../saved_models/dpo_A_lr1e-6 --log_file ../results/dpo_train_log_A_lr1e-6.jsonl
```

### 6. Evaluate

Each command prints program, execution and answer accuracy and saves the predictions. For example, on the validation set:

```bash
python eval_sft.py --model_dir ../saved_models/sft_A --split val-clean \
    --output_file ../results/sftA_val_predictions.jsonl
python eval_sft.py --model_dir ../saved_models/dpo_A_lr1e-6 --split val-clean \
    --output_file ../results/dpo_A_lr1e-6_val_predictions.jsonl
```

Use `--split test-clean` for the test set. The untuned baseline is evaluated with:

```bash
python eval_sft.py --model_dir Qwen/Qwen3-0.6B --prompt_style instruct --split val-clean \
    --output_file ../results/untuned_val_predictions.jsonl
```

### 7. KL divergence from SFT_A

```bash
python estimate_kl.py --policy_dir ../saved_models/dpo_A_lr1e-6 --ref_dir ../saved_models/sft_A \
    --split val-clean --output_file ../results/kl_dpo_A_lr1e-6.jsonl
```

### Using the trained models instead of training

Any `--model_dir`, `--sft_model_dir` or `--policy_dir` can be given a Hugging Face model ID instead of a local folder, for example:

```bash
python eval_sft.py --model_dir Rutuja-cds/qwen3-0.6b-finqa-exp2-dpo-B-lr1e-6 --split test-clean \
    --output_file ../results/dpo_B_lr1e-6_test_predictions.jsonl
```

## Acknowledgements

FinQA dataset and evaluation code: [czyssrs/FinQA](https://github.com/czyssrs/FinQA) (Chen et al., 2021), MIT License. Base model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).
