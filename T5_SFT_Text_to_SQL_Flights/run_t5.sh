#!/bin/bash
# Final configuration (the defaults in src/train_t5.py, written out here for clarity).
# Run from this folder, with data/ in place (see README). Needs an NVIDIA GPU
# (about 3 minutes per epoch on an RTX 4090).
#   writes: checkpoints/ft_experiments/experiment/{best,last}/
#           results/t5_ft_experiment_{dev,test}.sql, records/t5_ft_experiment_{dev,test}.pkl
python src/train_t5.py --finetune \
  --learning_rate 5e-4 --weight_decay 0.01 \
  --scheduler_type cosine --num_warmup_epochs 1 \
  --max_n_epochs 20 --patience_epochs 4 \
  --batch_size 16 --test_batch_size 64 \
  --experiment_name experiment
