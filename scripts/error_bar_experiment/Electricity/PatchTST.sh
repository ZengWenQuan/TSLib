
if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96_s2021 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_96_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96_s2022 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_96_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_96_s2023 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_96_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192_s2021 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_192_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192_s2022 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_192_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_192_s2023 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_192_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336_s2021 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_336_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336_s2022 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_336_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_336_s2023 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_336_s2023.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720_s2021 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2021 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_720_s2021.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720_s2022 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2022 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_720_s2022.log 2>&1


if [ ! -d "./logs/error_bar_experiment/Electricity" ]; then
  mkdir -p ./logs/error_bar_experiment/Electricity
fi

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id Electricity_96_720_s2023 \
  --model PatchTST \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 --batch_size 128 --patch_len 16 --stride 8 \
  --seed 2023 \
  --itr 1 > ./logs/error_bar_experiment/Electricity/PatchTST_96_720_s2023.log 2>&1

