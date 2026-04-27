
import torch
import sys
import os
sys.path.append(os.getcwd())  # 确保能导入项目中的模块

from models import ChronoMixer as MSTFN 

class Config:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 超参数配置字典 (从附录中提取)
# 格式: 'Dataset': {pred_len: {params...}}
configs = {
    'ETTh1': {
        96:  {'d_model': 64,  'num_layers': 3, 'patch_len': 32, 'enc_in': 7, 'seq_len': 96},
        192: {'d_model': 128, 'num_layers': 2, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
        336: {'d_model': 32,  'num_layers': 2, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
        720: {'d_model': 32,  'num_layers': 2, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
    },
    'ETTh2': {
        96:  {'d_model': 128, 'num_layers': 2, 'patch_len': 32, 'enc_in': 7, 'seq_len': 96},
        192: {'d_model': 64,  'num_layers': 2, 'patch_len': 32, 'enc_in': 7, 'seq_len': 96},
        336: {'d_model': 128, 'num_layers': 2, 'patch_len': 32, 'enc_in': 7, 'seq_len': 96},
        720: {'d_model': 64,  'num_layers': 4, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
    },
    'ETTm1': {
        96:  {'d_model': 256, 'num_layers': 2, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
        192: {'d_model': 256, 'num_layers': 2, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
        336: {'d_model': 128, 'num_layers': 3, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
        720: {'d_model': 32,  'num_layers': 3, 'patch_len': 8,  'enc_in': 7, 'seq_len': 96},
    },
    'ETTm2': {
        96:  {'d_model': 64,  'num_layers': 3, 'patch_len': 32, 'enc_in': 7, 'seq_len': 96},
        192: {'d_model': 32,  'num_layers': 4, 'patch_len': 16, 'enc_in': 7, 'seq_len': 96},
        336: {'d_model': 256, 'num_layers': 2, 'patch_len': 16, 'enc_in': 7, 'seq_len': 96},
        720: {'d_model': 256, 'num_layers': 2, 'patch_len': 16, 'enc_in': 7, 'seq_len': 96},
    },
    'Weather': {
        96:  {'d_model': 64, 'num_layers': 3, 'patch_len': 8, 'enc_in': 21, 'seq_len': 96},
        192: {'d_model': 64, 'num_layers': 3, 'patch_len': 8, 'enc_in': 21, 'seq_len': 96},
        336: {'d_model': 32, 'num_layers': 3, 'patch_len': 8, 'enc_in': 21, 'seq_len': 96},
        720: {'d_model': 64, 'num_layers': 3, 'patch_len': 8, 'enc_in': 21, 'seq_len': 96},
    },
    # Electricity 和 Traffic 变量较多，但模型架构是 Channel Independent，d_model 是针对 patch 的
    'Electricity': {
        96:  {'d_model': 128, 'num_layers': 3, 'patch_len': 8,  'enc_in': 321, 'seq_len': 96},
        # ... 其他省略，因为模型大小主要取决于d_model和layers，与enc_in关系不大(如果是CI)
        # 但因为 ChronoMixer 有 Variable-specific head 吗？如果有，enc_in 会影响参数量
    }
}

print(f"{'Dataset':<12} {'Horizon':<8} {'d_model':<8} {'Layers':<8} {'Patch':<8} {'Params':<15} {'Params(M)':<10}")
print("-" * 80)

total_params_all = []

for dataset, preds in configs.items():
    if dataset not in ['Electricity', 'Traffic']: # 暂时跑 ETT 和 Weather
        for pred_len, cfg in preds.items():
            # 构建配置对象
            args = Config(
                task_name='long_term_forecast',
                seq_len=cfg['seq_len'],
                label_len=48, # 默认
                pred_len=pred_len,
                enc_in=cfg['enc_in'],
                dec_in=cfg['enc_in'],
                c_out=cfg['enc_in'],
                d_model=cfg['d_model'],
                n_heads=4, # 默认
                e_layers=cfg['num_layers'], # 注意：模型中是用 e_layers 还是 num_layers？通常 run.py 传 e_layers
                d_ff=cfg['d_model'] * 4, # 默认 d_ff 通常是 4倍 d_model
                dropout=0.1,
                activation='gelu',
                output_attention=False,
                patch_len=cfg['patch_len'],
                stride=cfg.get('patch_len', 8) // 2 # 默认 stride 是 patch_len/2
            )
            
            # 实例化模型
            try:
                model = MSTFN.Model(args)
                params = count_parameters(model)
                total_params_all.append(params)
                print(f"{dataset:<12} {pred_len:<8} {cfg['d_model']:<8} {cfg['num_layers']:<8} {cfg['patch_len']:<8} {params:<15,d} {params/1e6:<10.4f}")
            except Exception as e:
                print(f"Error creating model for {dataset} {pred_len}: {e}")

print("-" * 80)
if total_params_all:
    avg_params = sum(total_params_all) / len(total_params_all)
    print(f"Average Params across {len(total_params_all)} settings: {avg_params:,.0f} ({avg_params/1e6:.4f} M)")
