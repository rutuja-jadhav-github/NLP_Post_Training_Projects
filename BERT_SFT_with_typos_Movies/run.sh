#!/bin/bash
# Run from this folder:  bash run.sh <stage>
#   preview   print 5 clean/typo example pairs and exit (no model, CPU is fine)
#   debug     quick check of the training loop: 4,000 train / 1,000 test reviews
#             (note: writes to ./out and overwrites results/out_original.txt)
#   baseline  fine-tune on 25,000 reviews; evaluate on the clean and the typo test set
#   augmented retrain on 25,000 + 5,000 typo reviews; evaluate on the typo and the clean test set
#   all       baseline, then augmented
# Training needs an NVIDIA GPU (about 16 min for baseline and 19 min for augmented on an RTX 4090).
set -e

case "$1" in
  preview)
    python src/main.py --eval_transformed --debug_transformation
    ;;
  debug)
    python src/main.py --train --eval --debug_train
    ;;
  baseline)
    python src/main.py --train --eval                        # results/out_original.txt
    python src/main.py --eval_transformed                    # results/out_transformed.txt
    ;;
  augmented)
    python src/main.py --train_augmented --eval_transformed  # results/out_augmented_transformed.txt
    python src/main.py --eval --model_dir ./out_augmented    # results/out_augmented_original.txt
    ;;
  all)
    bash "$0" baseline
    bash "$0" augmented
    ;;
  *)
    echo "usage: bash run.sh {preview|debug|baseline|augmented|all}"
    exit 1
    ;;
esac
