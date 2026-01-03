"""
MSTFN_LGD: Multi-Scale Temporal Fusion Network with Local-Global Dual Stream

核心创新: 局部-全局双流架构 - 分别处理细节和趋势
- 局部流: 关注短期模式，使用小感受野卷积
- 全局流: 关注长期趋势，使用全局池化
- 自适应门控: 决定每个位置更依赖局部还是全局

设计思路:
- 时序预测需要同时理解局部细节和全局趋势
- 但这两种信息的处理方式应该不同
- 局部信息需要保留细粒度变化
- 全局信息需要捕获整体走势

本模型的创新点:
- 显式分离局部和全局处理路径
- 自适应门控决定每个位置的融合比例
- 轻量级设计，使用深度可分离卷积
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LocalGlobalDualStream(nn.Module):
    """
    局部-全局双流模块 - 分别处理细节和趋势
    
    设计:
    - 局部流: 小感受野卷积，捕获短期波动
    - 全局流: 全局池化+投影，捕获长期趋势
    - 交互门: 自适应决定融合比例
    """
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        
        # 局部流: 深度可分离卷积，小感受野
        self.local_stream = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model // 4),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model // 4),
            nn.Dropout(dropout)
        )
        
        # 全局流: 全局池化 + MLP
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_stream = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
        # 交互门: 决定局部和全局的融合比例
        self.interaction_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        # 最终融合
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        """
        x: (B, N, D) - patch序列
        返回: (B, N, D) - 融合后的特征
        """
        B, N, D = x.shape
        
        # 局部流
        x_local = x.transpose(1, 2)  # (B, D, N)
        local_out = self.local_stream(x_local).transpose(1, 2)  # (B, N, D)
        
        # 全局流
        global_feat = self.global_pool(x_local).squeeze(-1)  # (B, D)
        global_feat = self.global_stream(global_feat)  # (B, D)
        global_out = global_feat.unsqueeze(1).expand(-1, N, -1)  # (B, N, D)
        
        # 自适应门控融合
        gate_input = torch.cat([local_out, global_out], dim=-1)  # (B, N, 2D)
        gate = self.interaction_gate(gate_input)  # (B, N, D)
        
        # 加权融合: gate控制局部vs全局的比例
        fused = gate * local_out + (1 - gate) * global_out
        
        # 最终输出
        output = self.fusion(torch.cat([fused, x], dim=-1))
        output = self.norm(output + x)  # 残差连接
        
        return output


class AdaptivePatchEmbedding(nn.Module):
    """自适应Patch嵌入"""
    def __init__(self, d_model, patch_lens=[8, 16, 24], dropout=0.1):
        super().__init__()
        self.patch_lens = patch_lens
        
        self.embeddings = nn.ModuleList([
            nn.Linear(pl, d_model) for pl in patch_lens
        ])
        
        self.patch_selector = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, len(patch_lens)),
            nn.Softmax(dim=-1)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, global_feat):
        patch_weights = self.patch_selector(global_feat)
        
        all_embeddings = []
        target_num_patches = None
        
        for i, (patch_len, embedding) in enumerate(zip(self.patch_lens, self.embeddings)):
            stride = patch_len // 2
            if x.size(-1) >= patch_len:
                patches = x.unfold(-1, patch_len, stride)
            else:
                padded = F.pad(x, (0, patch_len - x.size(-1)))
                patches = padded.unsqueeze(1)
            
            emb = embedding(patches)
            
            if target_num_patches is None:
                target_num_patches = emb.size(1)
            elif emb.size(1) != target_num_patches:
                emb = F.interpolate(emb.transpose(1, 2), target_num_patches, mode='linear', align_corners=False).transpose(1, 2)
            
            all_embeddings.append(emb)
        
        patch_weights = patch_weights.unsqueeze(1).unsqueeze(-1)
        stacked = torch.stack(all_embeddings, dim=2)
        fused = (stacked * patch_weights).sum(dim=2)
        
        return self.dropout(fused)


class AdaptiveScalePredictor(nn.Module):
    """自适应尺度预测器"""
    def __init__(self, d_model, num_scales=3):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, num_scales),
            nn.Softplus()
        )
        self.base_scales = nn.Parameter(torch.tensor([0.5, 1.0, 2.0][:num_scales]))
    
    def forward(self, x):
        adjustments = self.predictor(x)
        scales = self.base_scales.unsqueeze(0) * (0.5 + adjustments)
        return F.softmax(scales, dim=-1)


class AdaptiveScaleMixer(nn.Module):
    """自适应尺度MLP-Mixer"""
    def __init__(self, d_model, num_scales=3, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.scale_weights_proj = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_scales)
        ])
        
        self.channel_mixing = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x, scale_weights):
        scale_outputs = [self.norm(x)]
        for proj in self.scale_weights_proj:
            scale_outputs.append(proj(scale_outputs[0]))
        scale_outputs = scale_outputs[1:]
        
        scale_weights = scale_weights.unsqueeze(1).unsqueeze(-1)
        stacked = torch.stack(scale_outputs, dim=2)
        x = x + (stacked * scale_weights).sum(dim=2)
        x = x + self.channel_mixing(x)
        
        return x


class AdaptiveFusionModule(nn.Module):
    """自适应融合模块"""
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.weight_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x):
        weights = F.softmax(self.weight_net(x), dim=1)
        aggregated = (x * weights).sum(dim=1)
        return self.norm(self.fusion(aggregated) + aggregated)


class Model(nn.Module):
    """
    MSTFN_LGD: Local-Global Dual Stream
    
    基于MSTFN_MLP_Adaptive，核心改进:
    - 局部-全局双流架构
    - 局部流捕获短期细节
    - 全局流捕获长期趋势
    - 自适应门控融合
    """
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        self.num_scales = getattr(configs, 'num_scales', 3)
        self.mlp_ratio = getattr(configs, 'mlp_ratio', 2)
        self.num_layers = getattr(configs, 'num_layers', 2)
        patch_len = getattr(configs, 'patch_len', 16)
        self.patch_lens = [patch_len // 2, patch_len, int(patch_len * 1.5)]
        
        base_patch_len = self.patch_lens[1]
        self.num_patches = (configs.seq_len - base_patch_len) // (base_patch_len // 2) + 1
        
        # 全局特征提取
        self.global_encoder = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.d_model)
        )
        
        # 自适应尺度预测器
        self.scale_predictor = AdaptiveScalePredictor(configs.d_model, self.num_scales)
        
        # 自适应Patch嵌入
        self.patch_embedding = AdaptivePatchEmbedding(
            configs.d_model, self.patch_lens, configs.dropout
        )
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, configs.d_model) * 0.02)
        
        # 局部-全局双流模块 (核心创新)
        self.lg_streams = nn.ModuleList([
            LocalGlobalDualStream(configs.d_model, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        # 自适应尺度MLP-Mixer层
        self.mixer_layers = nn.ModuleList([
            AdaptiveScaleMixer(configs.d_model, self.num_scales, self.mlp_ratio, configs.dropout)
            for _ in range(self.num_layers)
        ])
        
        # 自适应融合
        self.fusion = AdaptiveFusionModule(configs.d_model, configs.dropout)
        
        # 任务特定输出头
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            self.projection = nn.Linear(configs.d_model, self.pred_len)
        elif self.task_name == 'imputation':
            self.projection = nn.Linear(configs.d_model, configs.seq_len)
        elif self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.seq_len)
        elif self.task_name == 'classification':
            self.projection = nn.Sequential(
                nn.GELU(), nn.Dropout(configs.dropout),
                nn.Linear(configs.d_model, configs.num_class)
            )
    
    def _encode(self, x_enc):
        batch_size, seq_len, n_vars = x_enc.shape
        
        # 归一化
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        
        x = rearrange(x_enc, 'b l v -> (b v) l')
        
        # 全局特征
        global_feat = self.global_encoder(x)
        scale_weights = self.scale_predictor(global_feat)
        
        # Patch嵌入
        x = self.patch_embedding(x, global_feat)
        
        # 位置编码
        if x.size(1) != self.pos_embedding.size(1):
            pos_emb = F.interpolate(self.pos_embedding.transpose(1, 2), x.size(1), mode='linear').transpose(1, 2)
        else:
            pos_emb = self.pos_embedding
        x = x + pos_emb
        
        # 交替: 局部-全局双流 + 尺度Mixer
        for lg_stream, mixer in zip(self.lg_streams, self.mixer_layers):
            x = lg_stream(x)  # 局部-全局融合
            x = mixer(x, scale_weights)  # 尺度混合
        
        enc_out = self.fusion(x)
        return enc_out, n_vars, means, stdev
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out, n_vars, means, stdev = self._encode(x_enc)
        output = self.projection(enc_out).view(x_enc.size(0), n_vars, -1).permute(0, 2, 1)
        return output * stdev + means
    
    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        enc_out, n_vars, means, stdev = self._encode(x_enc)
        output = self.projection(enc_out).view(x_enc.size(0), n_vars, -1).permute(0, 2, 1)
        return output * stdev + means
    
    def anomaly_detection(self, x_enc):
        enc_out, n_vars, means, stdev = self._encode(x_enc)
        output = self.projection(enc_out).view(x_enc.size(0), n_vars, -1).permute(0, 2, 1)
        return output * stdev + means
    
    def classification(self, x_enc, x_mark_enc):
        enc_out, n_vars, _, _ = self._encode(x_enc)
        enc_out = enc_out.view(x_enc.size(0), n_vars, -1).mean(dim=1)
        return self.projection(enc_out)
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            return self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)
        if self.task_name == 'classification':
            return self.classification(x_enc, x_mark_enc)
        return None
