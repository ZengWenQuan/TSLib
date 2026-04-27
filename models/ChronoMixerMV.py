"""
ChronoMixer-MV (Multivariate Variant): 多变量联合版本

核心改进:
1. Patch Embedding阶段不分离变量，每个patch包含所有变量的联合信息
2. 从[B, L, V] -> [B, P, V*patch_len] -> [B, P, D]的映射
3. 在embedding层就实现了隐式的通道混合
4. 保持原有的LG-Mixer时间维度混合机制

与原版ChronoMixer的区别:
- 原版: [B,L,V] -> rearrange -> [B*V,L] -> patch -> [B*V,P,D] (变量独立)
- MV版: [B,L,V] -> patch -> [B,P,V*patch_len] -> [B,P,D] (变量融合)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultivariatePatchEmbedding(nn.Module):
    """
    多变量联合Patch Embedding
    将[B, L, V]的输入在时间维度分patch，每个patch包含所有变量信息
    最后展平变量和patch_len维度，通过线性层映射到d_model
    """
    def __init__(self, num_vars, d_model, patch_len=16, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = patch_len // 2
        self.num_vars = num_vars
        
        # 投影层：将 V*patch_len 映射到 d_model
        # 这里隐式地实现了变量间的交互
        self.proj = nn.Linear(num_vars * patch_len, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x: [B, L, V]
        B, L, V = x.shape
        
        # 在时间维度L上做unfold，保留V
        # [B, L, V] -> [B, V, L]
        x = x.permute(0, 2, 1)  # [B, V, L]
        
        if x.size(-1) >= self.patch_len:
            # unfold在最后一维: [B, V, L] -> [B, V, num_patches, patch_len]
            patches = x.unfold(dimension=2, size=self.patch_len, step=self.stride)
        else:
            # 序列太短，padding
            x_padded = F.pad(x, (0, self.patch_len - x.size(-1)))
            patches = x_padded.unsqueeze(2)  # [B, V, 1, patch_len]
        
        # patches: [B, V, P, patch_len]
        # 调整维度顺序: [B, V, P, patch_len] -> [B, P, V, patch_len]
        patches = patches.permute(0, 2, 1, 3)  # [B, P, V, patch_len]
        
        # Flatten最后两维: [B, P, V, patch_len] -> [B, P, V*patch_len]
        B, P, V, L_patch = patches.shape
        patches_flat = patches.reshape(B, P, V * L_patch)
        
        # 线性投影: [B, P, V*patch_len] -> [B, P, D]
        # 这一步实现了跨变量的信息融合
        embedded = self.proj(patches_flat)
        
        return self.dropout(embedded)  # [B, P, D]


class GlobalAttentionBranch(nn.Module):
    """
    全局分支：通过全注意力机制捕捉长程依赖
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = d_model ** -0.5
        
    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        
        # 生成 Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 计算 Attention Score
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Softmax & Dropout
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Weighted Sum
        out = torch.matmul(attn, v)
        
        return out


class ContextAwareGate(nn.Module):
    """
    上下文感知门控机制
    结合局部特征和全局上下文，生成自适应的门控系数
    """
    def __init__(self, d_model, reduction=4):
        super().__init__()
        # 全局上下文建模
        self.avg_pool = nn.AdaptiveAvgPool1d(1) 
        
        # 上下文 MLP
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model // reduction, bias=False),
            nn.GELU(),
            nn.Linear(d_model // reduction, d_model, bias=False)
        )
        
        # 局部特征建模
        self.local_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        # x: [B, N, D]
        B, N, D = x.shape
        
        # 1. 计算局部激活
        local_act = self.local_proj(x)  # [B, N, D]
        
        # 2. 计算全局上下文偏置
        context = self.avg_pool(x.transpose(1, 2)).squeeze(-1)  # [B, D]
        global_bias = self.context_mlp(context).unsqueeze(1)  # [B, 1, D]
        
        # 3. 融合并生成门控系数
        return torch.sigmoid(local_act + global_bias)


class UnifiedLGMixer(nn.Module):
    """
    统一的局部-全局混合器
    在时间维度(patch序列)上进行自适应的局部-全局特征融合
    """
    def __init__(self, d_model, num_patches, mlp_ratio=2, dropout=0.1):
        super().__init__()
        # Local Flow: 深度可分离卷积
        self.local_conv = nn.Conv1d(d_model, d_model, 3, padding=1, groups=d_model)
        self.local_proj = nn.Conv1d(d_model, d_model, 1)
        
        # Global Flow: 全注意力
        self.global_attn = GlobalAttentionBranch(d_model, dropout=dropout)
        
        # 自适应门控
        self.gate = ContextAwareGate(d_model)
        
        # Feed-Forward Network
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
        # x: [B, N, D]
        B, N, D = x.shape
        
        # Local Branch
        x_t = x.transpose(1, 2)  # [B, D, N]
        local_out = self.local_proj(self.local_conv(x_t)).transpose(1, 2)  # [B, N, D]
        
        # Global Branch
        global_out = self.global_attn(x)  # [B, N, D]
        
        # Adaptive Gating
        gate = self.gate(x)  # [B, N, D]
        fused = gate * local_out + (1 - gate) * global_out
        
        # Residual & Norm
        x = self.norm1(x + fused)
        x = self.norm2(x + self.FFN(x))
        
        return x


class Model(nn.Module):
    """
    ChronoMixer-MV 主模型
    使用多变量联合Patch策略的ChronoMixer变体
    """
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        self.enc_in = configs.enc_in
        
        self.num_layers = getattr(configs, 'num_layers', 3)
        self.patch_len = getattr(configs, 'patch_len', 16)
        
        # 计算 Patch 数量
        self.num_patches = (configs.seq_len - self.patch_len) // (self.patch_len // 2) + 1
        
        # 多变量联合Patch Embedding
        self.patch_embedding = MultivariatePatchEmbedding(
            configs.enc_in,  # 变量数量
            configs.d_model, 
            self.patch_len, 
            configs.dropout
        )
        
        # 位置编码
        self.pos_embedding = nn.Parameter(
            torch.randn(1, self.num_patches, configs.d_model) * 0.02
        )
        
        # LG-Mixer 层
        self.layers = nn.ModuleList([
            UnifiedLGMixer(
                configs.d_model, 
                self.num_patches, 
                2, 
                configs.dropout
            )
            for _ in range(self.num_layers)
        ])
        
        self.norm = nn.LayerNorm(configs.d_model)
        
        # 输出头
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            nf = configs.d_model * self.num_patches
            self.head = nn.Sequential(
                nn.Flatten(start_dim=-2),  # [B, P, D] -> [B, P*D]
                nn.Linear(nf, self.pred_len * self.c_out),
                nn.Dropout(configs.dropout)
            )
        else:
            self.projection = nn.Linear(
                configs.d_model, 
                self.pred_len if self.task_name in ['long_term_forecast', 'short_term_forecast'] else configs.seq_len
            )
    
    def _encode(self, x_enc):
        """
        编码器
        输入: [B, L, V]
        输出: [B, P, D]
        """
        B, L, V = x_enc.shape
        
        # RevIN 归一化
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        x_enc = x_enc / stdev
        
        # Patch Embedding (不分离变量，直接生成[B, P, D])
        x = self.patch_embedding(x_enc)  # [B, P, D]
        
        # 位置编码
        if x.size(1) != self.pos_embedding.size(1):
            pos_emb = F.interpolate(
                self.pos_embedding.transpose(1, 2), 
                x.size(1), 
                mode='linear'
            ).transpose(1, 2)
        else:
            pos_emb = self.pos_embedding
        
        x = x + pos_emb  # [B, P, D]
        
        # 通过LG-Mixer层
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        
        return x, means, stdev  # [B, P, D], [B, 1, V], [B, 1, V]
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """预测任务"""
        enc_out, means, stdev = self._encode(x_enc)  # [B, P, D]
        
        # 通过输出头
        dec_out = self.head(enc_out)  # [B, pred_len*c_out]
        dec_out = dec_out.view(
            x_enc.size(0), 
            self.pred_len, 
            self.c_out
        )  # [B, pred_len, c_out]
        
        # 反归一化
        if self.task_name != 'external_regression':
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        
        return dec_out
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast', 'external_regression']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        return None
