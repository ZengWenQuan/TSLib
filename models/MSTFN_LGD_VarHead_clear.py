"""
MSTFN_LGD_VarHead: Variable-wise Independent Head

基于MSTFN_LGD_Simple，使用TimeXer风格的输出头:
- 每个变量独立的输出头
- Flatten + Linear投影
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class FlattenHead(nn.Module):
    """TimeXer风格的输出头"""
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)
    
    def forward(self, x):
        # x: [bs, n_vars, d_model, patch_num]
        x = self.flatten(x)
        # x: [bs, n_vars, d_model * patch_num] -> [bs, n_vars, nf]
        x = self.linear(x)
        # x: [bs, n_vars, target_window]
        x = self.dropout(x)
        return x


class SimplePatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len=16, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len // 2
        self.proj = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: [bs * n_vars, seq_len]
        if x.size(-1) >= self.patch_len:
            patches = x.unfold(-1, self.patch_len, self.stride)
            # patches: [bs * n_vars, patch_num, patch_len]
        else:
            patches = F.pad(x, (0, self.patch_len - x.size(-1))).unsqueeze(1)
            # patches: [bs * n_vars, 1, patch_len]
        
        # self.proj(patches): [bs * n_vars, patch_num, d_model]
        return self.dropout(self.proj(patches))


class UnifiedLGMixer(nn.Module):
    def __init__(self, d_model, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        self.global_proj = nn.Linear(d_model * 2, d_model)
        self.gate = nn.Linear(d_model, 1)
        self.channel_mix = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: [bs * n_vars, patch_num, d_model] -> let's call shape [B, N, D]
        B, N, D = x.shape
        
        # --- Local Branch ---
        x_t = x.transpose(1, 2) 
        # x_t: [B, D, N]
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)
        # local_out: [B, N, D]
        
        # --- Global Branch ---
        mean = x.mean(dim=1, keepdim=True) # [B, 1, D]
        std = x.std(dim=1, keepdim=True)   # [B, 1, D]
        global_stat = torch.cat([mean, std], dim=-1) # [B, 1, 2D]
        global_out = self.global_proj(global_stat).expand(-1, N, -1)
        # global_out: [B, N, D]
        
        # --- Gating & Fusion ---
        gate = torch.sigmoid(self.gate(x)) # [B, N, 1]
        fused = gate * local_out + (1 - gate) * global_out # [B, N, D]
        
        x = self.norm1(x + fused) # Residual 1
        
        # --- Channel Mixing (MLP) ---
        x = self.norm2(x + self.channel_mix(x)) # Residual 2
        
        return x


class Model(nn.Module):
    """
    MSTFN_LGD_VarHead: Variable-wise Independent Head
    
    - TimeXer风格的变量独立输出头
    - Flatten + Linear投影
    """
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        self.num_layers = getattr(configs, 'num_layers', 3)
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.num_patches = (configs.seq_len - self.patch_len) // (self.patch_len // 2) + 1
        
        self.patch_embedding = SimplePatchEmbedding(configs.d_model, self.patch_len, configs.dropout)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, configs.d_model) * 0.02)
        
        self.layers = nn.ModuleList([
            UnifiedLGMixer(configs.d_model, 2, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        self.norm = nn.LayerNorm(configs.d_model)
        
        # TimeXer风格的输出头
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            nf = configs.d_model * self.num_patches
            self.head = FlattenHead(self.c_out, nf, self.pred_len, configs.dropout)
        else:
            self.projection = nn.Linear(configs.d_model, self.pred_len if self.task_name in ['long_term_forecast', 'short_term_forecast'] else configs.seq_len)
    
    def _encode(self, x_enc):
        # x_enc: [bs, seq_len, n_vars]
        B, L, V = x_enc.shape
        
        # Instance Normalization
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        # x_enc: [bs, seq_len, n_vars]
        
        # Channel Independence: Flatten batch and vars
        x = rearrange(x_enc, 'b l v -> (b v) l')
        # x: [bs * n_vars, seq_len]
        
        # Patch Embedding
        x = self.patch_embedding(x)
        # x: [bs * n_vars, patch_num, d_model]
        
        # Positional Encoding
        if x.size(1) != self.pos_embedding.size(1):
            pos_emb = F.interpolate(self.pos_embedding.transpose(1, 2), x.size(1), mode='linear').transpose(1, 2)
        else:
            pos_emb = self.pos_embedding
        x = x + pos_emb
        
        # Encoder Layers (UnifiedLGMixer)
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        return x, V, means, stdev
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # 1. Encoding
        # enc_out: [bs * n_vars, patch_num, d_model]
        enc_out, n_vars, means, stdev = self._encode(x_enc)
        
        # 2. Reshape for Variable-Specific Head
        # Reshape: (B*V, N, D) -> (B, V, D, N)
        # Note: FlattenHead expects [bs, n_vars, d_model, patch_num] or similar to flatten last dims
        enc_out = enc_out.view(x_enc.size(0), n_vars, enc_out.size(1), enc_out.size(2))
        # enc_out: [bs, n_vars, patch_num, d_model]
        enc_out = enc_out.permute(0, 1, 3, 2)
        # enc_out: [bs, n_vars, d_model, patch_num]
        
        # 3. Decoding (TimeXer style head)
        # FlattenHead input: [bs, n_vars, d_model, patch_num]
        dec_out = self.head(enc_out)
        # dec_out: [bs, n_vars, pred_len]
        
        dec_out = dec_out.permute(0, 2, 1)  
        # dec_out: [bs, pred_len, n_vars]
        
        # 4. De-Normalization
        if self.task_name != 'external_regression':
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return dec_out
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        return None
