#!/usr/bin/env bash
# Ablation: logret-only (100 channels) vs. the 3-channel panel. Same hyperparams otherwise.

if [ ! -d "./logs" ]; then mkdir ./logs; fi
if [ ! -d "./logs/LongForecasting" ]; then mkdir ./logs/LongForecasting; fi

export PYTORCH_ALLOC_CONF=expandable_segments:True

seq_len=336
model_name=PatchTST

root_path_name="/mnt/DATA01/media/vjerome2/Extreme Pro/kairos_phase4/data/"
data_path_name="kairos.duckdb"
model_id_name=kairos_panel_logret
data_name=duckdb_logret

random_seed=2021
for pred_len in 20
do
    python -u run_longExp.py \
      --random_seed $random_seed \
      --is_training 1 \
      --root_path "$root_path_name" \
      --data_path "$data_path_name" \
      --model_id ${model_id_name}_${seq_len}_${pred_len} \
      --model $model_name \
      --data $data_name \
      --features M \
      --freq d \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 100 \
      --e_layers 3 \
      --n_heads 16 \
      --d_model 128 \
      --d_ff 256 \
      --dropout 0.2 \
      --fc_dropout 0.2 \
      --head_dropout 0 \
      --patch_len 16 \
      --stride 8 \
      --des 'Exp' \
      --train_epochs 100 \
      --patience 20 \
      --use_amp \
      --itr 1 --batch_size 16 --learning_rate 0.0001 \
      > logs/LongForecasting/${model_name}_${model_id_name}_${seq_len}_${pred_len}.log
done
