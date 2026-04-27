"""
[BACKUP VERSION] ChronoMixer with Vector Gating (Full-Rank)

此版本为 ChronoMixer 的变体实现，其门控机制 (ContextAwareGate) 为全量特征门控。
即：门控权重 G 的维度为 [B, N, D]，针对每一个特征维度 D 都有独立的门控值。

对比：
- 论文 (TNNLS) 版本: 采用 Scalar Gating (Rank-1 Constraint)，G 的维度为 [B, N, 1]。
- 此版本: 采用 Vector Gating，G 的维度为 [B, N, D]。

保留此文件用于消融实验对比 (Ablation Study) 或作为备份。
"""
"""
ChronoMixer: 一种具有自适应局部-全局混合机制的可扩展时间序列预测模型

核心架构:
1. 通道独立 (CI) 策略: 将多变量序列视为独立的单变量通道处理。
2. Patching & RevIN: 处理分布偏移并减少序列冗余。
3. 统一 LG-Mixer:
   - 局部分支: 深度可分离卷积，用于捕捉瞬态波动。
   - 全局分支: 全注意力机制，用于捕捉长程依赖。
   - 自适应门控: 根据信号内容动态融合局部和全局特征。
4. 平坦化投影头 (Flatten Head): 将编码特征直接投影至预测视野。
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


class GlobalAttentionBranch(nn.Module):
    """
    全局分支：通过全注意力机制捕捉长程依赖。
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        # Q, K, V 都使用完整 d_model 维度
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = d_model ** -0.5
        
    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        
        # 生成 Q, K, V
        # [B, N, D]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 计算 Attention Score
        # Q @ K.T -> [B, N, D] @ [B, D, N] -> [B, N, N]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Softmax & Dropout
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Weighted Sum
        # [B, N, N] @ [B, N, D] -> [B, N, D]
        out = torch.matmul(attn, v)
        
        return out


class ContextAwareGate(nn.Module):
    """
    上下文感知门控机制 (Context-Aware Gating)
    不仅利用局部特征，还聚合了全局上下文信息（即补丁序列的摘要），
    从而实现更精准的自适应局部-全局融合。
    """
    def __init__(self, d_model, reduction=4):
        super().__init__()
        # 全局上下文建模: 压缩序列维度提取 Patch 级的摘要
        self.avg_pool = nn.AdaptiveAvgPool1d(1) 
        
        # 上下文 MLP (SE-style)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // reduction, bias=False),
            nn.GELU(),
            nn.Linear(d_model // reduction, d_model, bias=False)
        )
        
        # 局部特征建模: 保持对每个 Patch 的独立感知
        self.local_proj = nn.Linear(d_model, d_model) # 升级为 Channel-wise 门控 [B, N, D]
        
    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        
        # 1. 计算局部激活
        local_act = self.local_proj(x) # [B, N, D]
        
        # 2. 计算全局上下文偏置
        # Pool over N (sequence length) -> [B, D, 1]
        context = self.avg_pool(x.transpose(1, 2)).squeeze(-1) # [B, D]
        global_bias = self.context_mlp(context).unsqueeze(1) # [B, 1, D]
        
        # 3. 融合并生成门控系数 (0~1)
        # 将上下文信息注入到局部决策中
        return torch.sigmoid(local_act + global_bias)


class UnifiedLGMixer(nn.Module):
    def __init__(self, d_model, num_patches, mlp_ratio=2, dropout=0.1, window_size=5):
        super().__init__()
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        
        # Global Flow (使用 GlobalAttentionBranch)
        self.global_attn = GlobalAttentionBranch(d_model, dropout=dropout)
        
        # 使用上下文感知门控替代简单的线性门控
        self.gate = ContextAwareGate(d_model)
        self.FFN = nn.Sequential(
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
        
        # Global (Global Attention WITHOUT Pooling)
        global_out = self.global_attn(x)
        
        # Gating
        gate = self.gate(x)
        fused = gate * local_out + (1 - gate) * global_out
        
        x = self.norm1(x + fused)
        x = self.norm2(x + self.FFN(x))
        return x


class Model(nn.Module):
    """
    ChronoMixer 主模型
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
