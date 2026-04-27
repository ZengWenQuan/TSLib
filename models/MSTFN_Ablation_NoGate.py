"""
MSTFN_Ablation_NoGate: 基于 GlobalAttn_NoPool 版本，移除门控机制（用简单加法融合替代）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from models.MSTFN_Ablation_GlobalAttn_NoPool import SimplePatchEmbedding, FlattenHead, GlobalNoPoolAttention


class UnifiedMixerNoGate(nn.Module):
    """移除门控机制，使用简单加法融合"""
    def __init__(self, d_model, num_patches, mlp_ratio=2, dropout=0.1, window_size=5):
        super().__init__()
        # Local Branch
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        
        # Global Branch
        self.global_attn = GlobalNoPoolAttention(d_model, dropout=dropout)
        
        # 移除 Gate，使用简单加法
        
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
        # x: [B, N, D]
        B, N, D = x.shape
        
        # Local
        x_t = x.transpose(1, 2)
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)
        
        # Global
        global_out = self.global_attn(x)
        
        # 直接相加融合，不使用门控
        fused = local_out + global_out
        
        x = self.norm1(x + fused)  # Residual 1
        x = self.norm2(x + self.channel_mix(x))  # Residual 2
        return x


class Model(nn.Module):
    """
    MSTFN_Ablation_NoGate: 基于 GlobalAttn_NoPool 版本，移除门控机制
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
            UnifiedMixerNoGate(configs.d_model, self.num_patches, 2, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        self.norm = nn.LayerNorm(configs.d_model)
        
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            nf = configs.d_model * self.num_patches
            self.head = FlattenHead(self.c_out, nf, self.pred_len, configs.dropout)
        else:
            self.projection = nn.Linear(configs.d_model, self.pred_len)
    
    def _encode(self, x_enc):
        B, L, V = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        
        x = rearrange(x_enc, 'b l v -> (b v) l')
        x = self.patch_embedding(x)
        
        if x.size(1) != self.pos_embedding.size(1):
            pos_emb = F.interpolate(self.pos_embedding.transpose(1, 2), x.size(1), mode='linear').transpose(1, 2)
        else:
            pos_emb = self.pos_embedding
        x = x + pos_emb
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        return x, V, means, stdev
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out, n_vars, means, stdev = self._encode(x_enc)
        
        enc_out = enc_out.view(x_enc.size(0), n_vars, enc_out.size(1), enc_out.size(2))
        enc_out = enc_out.permute(0, 1, 3, 2)
        
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        
        if self.task_name != 'external_regression':
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return dec_out
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        return None
