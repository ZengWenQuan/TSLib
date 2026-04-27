#!/bin/bash

# This script trains the MSTFN_Viz model on the ETTh1 dataset.
# The hyperparameters are set to the known best configuration for ETTh1.

export CUDA_VISIBLE_DEVICES=0

# --- Model & Experiment Configuration ---
MODEL_NAME="MSTFN_Viz"
DATASET_NAME="ETTh1"
PRED_LEN=96
SEQ_LEN=96
MODEL_ID="ETTh1_${SEQ_LEN}_${PRED_LEN}_${MODEL_NAME}_Viz"

# --- Hyperparameters for ETTh1 ---
D_MODEL=256
E_LAYERS=3 # This corresponds to num_layers
D_LAYERS=1 # Decoder layers, not used by MSTFN but required by runner
N_HEADS=8 # Not used by MSTFN but required by runner
D_FF=2048 # Not used by MSTFN but required by runner
DROPOUT=0.1
BATCH_SIZE=32
LEARNING_RATE=0.0001
PATCH_LEN=24
STRIDE=12 # Stride is usually patch_len / 2
NUM_LAYERS=3

echo "=== Starting Training for Visualization: ${MODEL_ID} ==="

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id $MODEL_ID \
  --model $MODEL_NAME \
  --data $DATASET_NAME \
  --features M \
  --seq_len $SEQ_LEN \
  --label_len 48 \
  --pred_len $PRED_LEN \
  --e_layers $E_LAYERS \
  --d_layers $D_LAYERS \
  --n_heads $N_HEADS \
  --d_model $D_MODEL \
  --d_ff $D_FF \
  --dropout $DROPOUT \
  --batch_size $BATCH_SIZE \
  --learning_rate $LEARNING_RATE \
  --patch_len $PATCH_LEN \
  --stride $STRIDE \
  --num_layers $NUM_LAYERS \
  --des "Viz_Training" \
  --itr 1 \
  --train_epochs 10 \
  --patience 3 


echo "=== Finished Training for ${MODEL_ID} ==="
echo "Model checkpoint saved in ./checkpoints/${MODEL_ID}_.../"
