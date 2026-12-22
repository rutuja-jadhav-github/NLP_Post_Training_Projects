#!/bin/bash
# The two ablations, run one after the other from this folder (logs: ablation_*.log).
# Each is the final configuration with exactly one change.
#
# Note: a very slow generated query can keep a background SQL thread alive after a run has
# finished, so the process may not exit (and keeps its GPU memory). run() therefore waits for the
# run's last output file (its test records) and then stops the process before starting the next.
COMMON="--finetune --learning_rate 5e-4 --weight_decay 0.01 --scheduler_type cosine --num_warmup_epochs 1 --max_n_epochs 20 --patience_epochs 4 --batch_size 16 --test_batch_size 64"

run () {   # $1 experiment name, then any extra arguments
  NAME=$1; shift
  python src/train_t5.py $COMMON --experiment_name "$NAME" "$@" > "$NAME.log" 2>&1 &
  P=$!
  while [ ! -f "records/t5_ft_${NAME}_test.pkl" ] && kill -0 $P 2>/dev/null; do sleep 30; done
  sleep 30; kill $P 2>/dev/null
}

run ablation_no_placeholder --no_lt_placeholder   # keep '<' as is (becomes <unk>)
run ablation_lr1e-4 --learning_rate 1e-4          # 5x lower learning rate (last value wins)
