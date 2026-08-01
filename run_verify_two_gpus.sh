#!/bin/bash
set -u

PROJECT=/data/dingcong/dual_ast
cd "$PROJECT" || exit 1

mkdir -p logs/verify/ce
mkdir -p logs/verify/mixup

echo "Starting Pure CE seeds 1-5 on GPU 0..."

nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

for seed in 1 2 3 4 5
do
    echo "===== CE seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=0 \
    bash scripts/verify/ce/run_dual_ast6_freeze3_ce_50ep_seed${seed}.sh

    status=$?

    echo "===== CE seed ${seed} finished: $(date), status=${status} ====="

    if [ ${status} -ne 0 ]; then
        echo "CE seed ${seed} failed. Stop CE sequence."
        exit ${status}
    fi
done
' > logs/verify/ce/launcher.log 2>&1 &

CE_PID=$!

echo "Starting Mixup seeds 1-5 on GPU 1..."

nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

for seed in 1 2 3 4 5
do
    echo "===== Mixup seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=1 \
    bash scripts/verify/mixup/run_dual_ast6_freeze3_mixup_50ep_seed${seed}.sh

    status=$?

    echo "===== Mixup seed ${seed} finished: $(date), status=${status} ====="

    if [ ${status} -ne 0 ]; then
        echo "Mixup seed ${seed} failed. Stop Mixup sequence."
        exit ${status}
    fi
done
' > logs/verify/mixup/launcher.log 2>&1 &

MIXUP_PID=$!

echo ""
echo "Pure CE launcher PID: ${CE_PID}"
echo "Mixup launcher PID:   ${MIXUP_PID}"
echo ""
echo "GPU 0: Pure CE seeds 1-5"
echo "GPU 1: Mixup seeds 1-5"
