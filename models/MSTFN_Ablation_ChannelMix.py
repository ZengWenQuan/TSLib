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
        # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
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
        if x.size(-1) >= self.patch_len:
            patches = x.unfold(-1, self.patch_len, self.stride)
        else:
            patches = F.pad(x, (0, self.patch_len - x.size(-1))).unsqueeze(1)
        return self.dropout(self.proj(patches))


class UnifiedLGMixer(nn.Module):
    """
    Ablation: Channel Mixing
    Explicitly mixes information across variables (channels).
    """
    def __init__(self, d_model, n_vars, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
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
        
        # Cross-Variable Mixing Layer
        self.cross_var_mix = nn.Linear(n_vars, n_vars)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: [B*V, N, D]
        B_V, N, D = x.shape
        
        # --- Standard LG Mixing (Channel Independent Part) ---
        x_t = x.transpose(1, 2)
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True)
        global_stat = torch.cat([mean, std], dim=-1)
        global_out = self.global_proj(global_stat).expand(-1, N, -1)
        gate = torch.sigmoid(self.gate(x))
        fused = gate * local_out + (1 - gate) * global_out
        x = self.norm1(x + fused)
        x = self.norm2(x + self.channel_mix(x))
        
        # --- Channel Mixing (Cross-Variable Part) ---
        # Reshape to [B, V, N, D]
        # We need to know B. B = B_V // n_vars
        B = B_V // self.n_vars
        x = x.view(B, self.n_vars, N, D)
        
        # Apply mixing on V dimension: [B, V, N, D] -> transpose -> [B, N, D, V] -> Linear -> [B, N, D, V] -> transpose
        x = x.permute(0, 2, 3, 1) # [B, N, D, V]
        x = self.cross_var_mix(x) 
        x = x.permute(0, 3, 1, 2).contiguous() # [B, V, N, D]
        
        # Flatten back to [B*V, N, D]
        x = x.view(B_V, N, D)
        
        return x


class Model(nn.Module):
    """
    MSTFN_Ablation_ChannelMix: 
    Introduces Channel Mixing to verify the benefit of Channel Independence.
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
        
        # Pass enc_in (n_vars) to Mixer for Channel Mixing
        self.layers = nn.ModuleList([
            UnifiedLGMixer(configs.d_model, configs.enc_in, 2, configs.dropout)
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
        
        # Reshape: (B*V, N, D) -> (B, V, D, N)
        enc_out = enc_out.view(x_enc.size(0), n_vars, enc_out.size(1), enc_out.size(2))
        enc_out = enc_out.permute(0, 1, 3, 2)
        
        # TimeXer风格输出头: (B, V, D, N) -> (B, V, pred_len)
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)  # (B, pred_len, V)
        
        # 反归一化
        if self.task_name != 'external_regression':
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return dec_out
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        return None
