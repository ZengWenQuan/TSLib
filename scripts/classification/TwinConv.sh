export CUDA_VISIBLE_DEVICES=0

model_name=TwinConv

echo "=== TwinConv 时间序列分类任务 ==="

# UEA时间序列分类
python -u run.py \
  --task_name classification \
  --is_training 1 \
  --root_path ./dataset/UEA/ \
  --model_id UEA_TwinConv \
  --model $model_name \
  --data UEA \
  --d_model 128 \
  --teacher_patch 16 \
  --student_patch 32 \
  --teacher_d_model 96 \
  --student_d_model 80 \
  --teacher_layers 3 \
  --student_layers 4 \
  --router_hidden 32 \
  --router_dropout 0.4 \
  --dropout 0.3 \
  --conv_dropout 0.2 \
  --lambda_distill 0.5 \
  --lambda_entropy 0.03 \
  --lambda_router_tv 0.1 \
  --lambda_feat_align 0.2 \
  --conv_reduction_ratio 4 \
  --multi_scale_dilations 1 2 4 \
  --use_depthwise_conv 1 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --patience 10 \
  --train_epochs 100 \
  --lradj type3 \
  --use_norm 0 \
  --jitter \
  --scaling \
  --des 'TwinConv-Classification' \
  --itr 1
