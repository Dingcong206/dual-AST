#!/usr/bin/env bash
set -e

cd /data/dingcong/dual_ast

/home/guest1/miniconda3/envs/patchmix/bin/python -u \
/data/dingcong/dual_ast/main.py \
  --tag dual_ast6_freeze3_classaware_50ep_seed5 \
  --dataset icbhi \
  --data_folder ./data/ \
  --seed 5 \
  --class_split lungsound \
  --n_cls 4 \
  --epochs 50 \
  --batch_size 8 \
  --num_workers 8 \
  --optimizer adamw \
  --learning_rate 5e-5 \
  --ast_learning_rate 1e-5 \
  --new_learning_rate 5e-5 \
  --classifier_learning_rate 1e-4 \
  --weight_decay 1e-4 \
  --weighted_loss \
  --class_weight_power 0.5 \
  --label_smoothing 0.05 \
  --cosine \
  --model dual_axis_ast \
  --ast_depth 6 \
  --freeze_ast_blocks 3 \
  --branch_dim 256 \
  --patch_mode square_matched \
  --time_mamba_layers 2 \
  --freq_attention_layers 2 \
  --freq_attention_heads 8 \
  --model_dropout 0.1 \
  --mixup_alpha 0.2 \
  --mixup_prob 0.5 \
  --class_aware_mixup \
  --disable_time_mamba \
  --disable_freq_attention \
  --test_fold official \
  --sample_rate 16000 \
  --desired_length 8 \
  --pad_types repeat \
  --nfft 1024 \
  --n_mels 128 \
  --resz 1 \
  --from_sl_official \
  --audioset_pretrained \
  --method ce
