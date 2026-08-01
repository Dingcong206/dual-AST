#!/bin/bash
set -u

PROJECT=/data/dingcong/dual_ast
cd "$PROJECT" || exit 1

mkdir -p logs/ablation/square_matched

nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

for seed in 1 2 3
do
    echo "===== square_matched seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=0 \
    bash scripts/ablation/square_matched/run_square_matched_mixup_50ep_seed${seed}.sh \
    > logs/ablation/square_matched/square_matched_mixup_50ep_seed${seed}.log \
    2>&1

    status=$?
    echo "===== square_matched seed ${seed} finished: status=${status}, $(date) ====="

    if [ ${status} -ne 0 ]; then
        exit ${status}
    fi
done
' > logs/ablation/square_matched/gpu0_launcher.log 2>&1 &

GPU0_PID=$!

nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

for seed in 4 5
do
    echo "===== square_matched seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=1 \
    bash scripts/ablation/square_matched/run_square_matched_mixup_50ep_seed${seed}.sh \
    > logs/ablation/square_matched/square_matched_mixup_50ep_seed${seed}.log \
    2>&1

    status=$?
    echo "===== square_matched seed ${seed} finished: status=${status}, $(date) ====="

    if [ ${status} -ne 0 ]; then
        exit ${status}
    fi
done
' > logs/ablation/square_matched/gpu1_launcher.log 2>&1 &

GPU1_PID=$!

echo "GPU 0 launcher PID: ${GPU0_PID}"
echo "GPU 1 launcher PID: ${GPU1_PID}"
echo "GPU 0 runs seeds 1, 2, 3"
echo "GPU 1 runs seeds 4, 5"
