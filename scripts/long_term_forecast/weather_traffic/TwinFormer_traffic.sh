export CUDA_VISIBLE_DEVICES=0

model_name=TwinFormer

# Traffic 96->96
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --e_layers 3 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --d_ff 512 \
  --teacher_patch 8 \
  --student_patch 32 \
  --teacher_d_model 192 \
  --student_d_model 128 \
  --teacher_layers 4 \
  --student_layers 6 \
  --d_ff 256 \
  --n_heads 8 \
  --router_hidden 64 \
  --lambda_distill 1.0 \
  --lambda_entropy 0.01 \
  --learning_rate 0.001 \
  --batch_size 16 \
  --des 'Exp' \
  --itr 1

# Traffic 96->192
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --e_layers 3 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --d_ff 512 \
  --teacher_patch 8 \
  --student_patch 32 \
  --teacher_d_model 192 \
  --student_d_model 128 \
  --teacher_layers 4 \
  --student_layers 6 \
  --d_ff 256 \
  --n_heads 8 \
  --router_hidden 64 \
  --lambda_distill 1.0 \
  --lambda_entropy 0.01 \
  --learning_rate 0.001 \
  --batch_size 16 \
  --des 'Exp' \
  --itr 1

# Traffic 96->336
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --e_layers 2 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --d_ff 512 \
  --teacher_patch 8 \
  --student_patch 32 \
  --teacher_d_model 192 \
  --student_d_model 128 \
  --teacher_layers 4 \
  --student_layers 6 \
  --d_ff 256 \
  --n_heads 8 \
  --router_hidden 64 \
  --lambda_distill 1.0 \
  --lambda_entropy 0.01 \
  --learning_rate 0.001 \
  --batch_size 16 \
  --des 'Exp' \
  --itr 1

# Traffic 96->720
python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id Traffic_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --e_layers 2 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --d_model 512 \
  --d_ff 512 \
  --teacher_patch 8 \
  --student_patch 32 \
  --teacher_d_model 192 \
  --student_d_model 128 \
  --teacher_layers 4 \
  --student_layers 6 \
  --d_ff 256 \
  --n_heads 8 \
  --router_hidden 64 \
  --lambda_distill 1.0 \
  --lambda_entropy 0.01 \
  --learning_rate 0.001 \
  --batch_size 16 \
  --des 'Exp' \
  --itr 1

