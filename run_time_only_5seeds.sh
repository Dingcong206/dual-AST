#!/usr/bin/env bash
set -u

cd /data/dingcong/dual_ast || exit 1

mkdir -p logs/ablation/time_only

for seed in 1 2 3 4 5
do
    echo "===== Time-only seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=0 \
    bash scripts/ablation/time_only/run_time_only_mixup_50ep_seed${seed}.sh \
    > logs/ablation/time_only/time_only_mixup_50ep_seed${seed}.log \
    2>&1

    status=$?

    echo "===== Time-only seed ${seed} finished: status=${status}, $(date) ====="

    if [ ${status} -ne 0 ]; then
        exit ${status}
    fi
done
