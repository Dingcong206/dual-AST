#!/usr/bin/env bash
set -u

cd /data/dingcong/dual_ast || exit 1

mkdir -p logs/ablation/time_only
mkdir -p logs/ablation/frequency_only

# ==========================================================
# GPU 0：Time-only，seed 1-5顺序运行
# ==========================================================
nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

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
' > logs/ablation/time_only/gpu0_launcher.log 2>&1 &

TIME_PID=$!

# ==========================================================
# GPU 1：Frequency-only，seed 1-5顺序运行
# ==========================================================
nohup bash -c '
cd /data/dingcong/dual_ast || exit 1

for seed in 1 2 3 4 5
do
    echo "===== Frequency-only seed ${seed} started: $(date) ====="

    CUDA_VISIBLE_DEVICES=1 \
    bash scripts/ablation/frequency_only/run_frequency_only_mixup_50ep_seed${seed}.sh \
    > logs/ablation/frequency_only/frequency_only_mixup_50ep_seed${seed}.log \
    2>&1

    status=$?

    echo "===== Frequency-only seed ${seed} finished: status=${status}, $(date) ====="

    if [ ${status} -ne 0 ]; then
        exit ${status}
    fi
done
' > logs/ablation/frequency_only/gpu1_launcher.log 2>&1 &

FREQ_PID=$!

echo "Time-only PID: ${TIME_PID}"
echo "Frequency-only PID: ${FREQ_PID}"
echo "GPU 0: Time-only seeds 1-5"
echo "GPU 1: Frequency-only seeds 1-5"
