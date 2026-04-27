
import torch
from models import ChronoMixerV2    

class Configs:
    def __init__(self):
        self.task_name = 'long_term_forecast'
        self.seq_len = 96
        self.pred_len = 96
        self.enc_in = 7
        self.c_out = 7
        self.d_model = 256
        self.num_layers = 3
        self.patch_len = 16
        self.dropout = 0.1

if __name__ == "__main__":
    # Define configurations for all datasets
    # Format: Dataset: {PredLen: (d_model, n_layers, patch_len)}
    # enc_in is defined separately
    
    datasets_enc_in = {
        'ETTh1': 7,
        'ETTh2': 7,
        'ETTm1': 7,
        'ETTm2': 7,
        'Weather': 21,
        'Electricity': 321,
        'Traffic': 862
    }
    
    all_configs = {
        'ETTh1': {
            96:  (64, 3, 32),
            192: (128, 2, 8),
            336: (32, 2, 8),
            720: (32, 2, 8)
        },
        'ETTh2': {
            96:  (128, 2, 32),
            192: (64, 2, 32),
            336: (128, 2, 32),
            720: (64, 4, 8)
        },
        'ETTm1': {
            96:  (64, 2, 16),
            192: (32, 2, 8),
            336: (32, 2, 8),
            720: (32, 3, 8)
        },
        'ETTm2': {
            96:  (64, 3, 32),
            192: (32, 4, 16),
            336: (256, 2, 16),
            720: (256, 2, 16)
        },
        'Weather': {
            96:  (64, 3, 8),
            192: (64, 3, 8),
            336: (32, 3, 8),
            720: (64, 3, 8)
        },
        'Electricity': {
            96:  (128, 3, 8),
            192: (256, 3, 16),
            336: (256, 3, 16),
            720: (256, 3, 32)
        },
        'Traffic': {
            96:  (256, 3, 24),
            192: (256, 3, 24),
            336: (256, 3, 24),
            720: (256, 3, 24)
        }
    }
    
    print(f"{'Dataset':<12} | {'Pred':<5} | {'dm':<4} | {'nl':<3} | {'pl':<3} | {'Params (M)':<10}")
    print("-" * 65)

    for dataset_name, configs_dict in all_configs.items():
        enc_in = datasets_enc_in[dataset_name]
        for pred_len, (d_model, n_layers, patch_len) in configs_dict.items():
            configs = Configs()
            configs.pred_len = pred_len
            configs.d_model = d_model
            configs.num_layers = n_layers
            configs.patch_len = patch_len
            configs.enc_in = enc_in
            configs.c_out = enc_in
            
            # Re-initialize model
            model = ChronoMixerV2.Model(configs)
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            print(f"{dataset_name:<12} | {pred_len:<5} | {d_model:<4} | {n_layers:<3} | {patch_len:<3} | {total_params / 1e6:<10.3f}") # 3 decimal places
        print("-" * 65)
