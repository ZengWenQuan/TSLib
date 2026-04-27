
if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_s2021 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_96_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_s2022 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_96_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96_s2023 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 96 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_96_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_s2021 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_192_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_s2022 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_192_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192_s2023 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_192_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_s2021 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_336_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_s2022 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_336_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336_s2023 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 336 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_336_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_s2021 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_720_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_s2022 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_720_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/ETTm2" ]; then
  mkdir -p ./logs/error_bar_experiment/ETTm2
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720_s2023 \
  --model TimeMixer \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 0 \
  --pred_len 720 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' --e_layers 2 --d_model 16 --d_ff 32 --batch_size 128 --learning_rate 0.01 --down_sampling_layers 3 --down_sampling_method avg --down_sampling_window 2 --patience 10 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/ETTm2/TimeMixer_96_720_s2023.log 2>&1

