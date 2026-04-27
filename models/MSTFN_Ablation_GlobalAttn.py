"""
MSTFN_Ablation_GlobalAttn: Global Attention with Channel Pooling

变体说明：
- 替换原有的稀疏注意力/全局MLP为一种特殊的全局注意力机制
- 机制：
  1. 对每个时间步的 d_model 维度进行自适应池化 (Adaptive Pooling) 压缩到 1 个通道。
  2. 基于这个 1 通道的特征计算 Q 和 K (Global Context)。
  3. 基于原始 d_model 特征计算 V。
  4. 计算全局注意力图 (N x N) 并加权求和。
- 目的：测试在降低 Query/Key 维度（极致压缩）的情况下，全局依赖的有效性。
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


class GlobalPoolAttention(nn.Module):
    """
    Global Pooling Attention (无库函数实现版)
    逻辑：
    1. Input: [B, N, D]
    2. Adaptive Pool -> [B, N, 1] (每个时间步压缩为一个标量)
    3. Q, K 由 compressed feature 生成 (维度 1)
    4. V 由 原始 feature 生成 (维度 D)
    5. Attention Map: [B, N, N] (全局关联)
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        # Q 和 K 都在 1 维度上操作 (极简)
        self.q_proj = nn.Linear(1, 1)
        self.k_proj = nn.Linear(1, 1)
        
        # V 保留完整信息量
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        
        # 1. 自适应池化到 1 个通道
        # F.adaptive_avg_pool1d 默认作用在最后一维 (L_in -> L_out)
        # 输入形状 (B, N, D) -> 把 D 当作长度池化为 1
        x_pool = F.adaptive_avg_pool1d(x, 1) # [B, N, 1]
        
        # 2. 生成 Q, K, V
        # Q, K: [B, N, 1]
        q = self.q_proj(x_pool)
        k = self.k_proj(x_pool)
        
        # V: [B, N, D]
        v = self.v_proj(x)
        
        # 3. 计算 Attention Score
        # Q @ K.T -> [B, N, 1] @ [B, 1, N] -> [B, N, N]
        # 这里的 scaling factor 为 sqrt(d_k)，此时 d_k=1
        scores = torch.matmul(q, k.transpose(-2, -1))
        
        # 4. Softmax & Dropout
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # 5. Weighted Sum
        # [B, N, N] @ [B, N, D] -> [B, N, D]
        out = torch.matmul(attn, v)
        
        return out


class UnifiedLGMixer(nn.Module):
    def __init__(self, d_model, num_patches, mlp_ratio=2, dropout=0.1, window_size=5):
        super().__init__()
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        
        # Global Flow 替换为 GlobalPoolAttention
        self.global_attn = GlobalPoolAttention(d_model, dropout=dropout)
        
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
        B, N, D = x.shape
        # Local
        x_t = x.transpose(1, 2)
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)
        
        # Global (Global Attention with Pooling)
        global_out = self.global_attn(x)
        
        # Gating
        gate = torch.sigmoid(self.gate(x))
        fused = gate * local_out + (1 - gate) * global_out
        
        x = self.norm1(x + fused)
        x = self.norm2(x + self.channel_mix(x))
        return x


class Model(nn.Module):
    """
    MSTFN_Ablation_GlobalAttn
    """
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        self.num_layers = getattr(configs, 'num_layers', 3)
        self.patch_len = getattr(configs, 'patch_len', 16)
        
        # 计算 Patch 数量 (stride = patch_len // 2)
        self.num_patches = (configs.seq_len - self.patch_len) // (self.patch_len // 2) + 1
        
        self.patch_embedding = SimplePatchEmbedding(configs.d_model, self.patch_len, configs.dropout)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, configs.d_model) * 0.02)
        
        # window_size 在这里不生效，但保留参数接口
        self.layers = nn.ModuleList([
            UnifiedLGMixer(configs.d_model, self.num_patches, 2, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        self.norm = nn.LayerNorm(configs.d_model)
        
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
