"""
ChronoMixerV2Viz: Visualization Version of ChronoMixerV2 (Patch-wise Gating)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)
    
    def forward(self, x):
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


class GlobalAttentionBranch(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = d_model ** -0.5
        
    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        return out


class ContextAwareGate(nn.Module):
    """
    V2: Patch-wise Scalar Gating
    """
    def __init__(self, d_model, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1) 
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // reduction, bias=False),
            nn.GELU(),
            nn.Linear(d_model // reduction, 1, bias=False)  # Output 1
        )
        self.local_proj = nn.Linear(d_model, 1)  # Output 1
        
    def forward(self, x):
        # x: [B, N, D]
        local_act = self.local_proj(x) 
        context = self.avg_pool(x.transpose(1, 2)).squeeze(-1) 
        global_bias = self.context_mlp(context).unsqueeze(1) 
        return torch.sigmoid(local_act + global_bias)


class UnifiedLGMixer(nn.Module):
    def __init__(self, d_model, num_patches, mlp_ratio=2, dropout=0.1, window_size=5):
        super().__init__()
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        
        self.global_attn = GlobalAttentionBranch(d_model, dropout=dropout)
        self.gate = ContextAwareGate(d_model) # V2 Gate
        
        self.FFN = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x, return_gate=False):
        B, N, D = x.shape
        x_t = x.transpose(1, 2)
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)
        global_out = self.global_attn(x)
        
        gate = self.gate(x) # [B, N, 1]
        fused = gate * local_out + (1 - gate) * global_out
        
        x = self.norm1(x + fused)
        x = self.norm2(x + self.FFN(x))
        
        if return_gate:
            return x, gate
        return x


class Model(nn.Module):
    """
    ChronoMixerV2Viz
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
            UnifiedLGMixer(configs.d_model, self.num_patches, 2, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        self.norm = nn.LayerNorm(configs.d_model)
        
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            nf = configs.d_model * self.num_patches
            self.head = FlattenHead(self.c_out, nf, self.pred_len, configs.dropout)
        else:
            self.projection = nn.Linear(configs.d_model, self.pred_len)
    
    def _encode(self, x_enc, return_gate=False):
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
        
        gates_list = []
        for layer in self.layers:
            if return_gate:
                x, gate = layer(x, return_gate=True)
                gates_list.append(gate)
            else:
                x = layer(x)
        
        x = self.norm(x)
        return x, V, means, stdev, gates_list
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out, n_vars, means, stdev, gates = self._encode(x_enc, return_gate=True)
        
        enc_out = enc_out.view(x_enc.size(0), n_vars, enc_out.size(1), enc_out.size(2))
        enc_out = enc_out.permute(0, 1, 3, 2)
        
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        
        if self.task_name != 'external_regression':
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return {'outputs': dec_out, 'gate_weights': gates}
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return None
