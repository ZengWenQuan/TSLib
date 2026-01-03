import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self.stdev + self.mean
            return x


class MultiStageSmoothingDecomposition(nn.Module):
    """多次平滑分解模块"""
    def __init__(self, smooth_window=7, smooth_iterations=3, padding_mode='reflect'):
        super(MultiStageSmoothingDecomposition, self).__init__()
        self.smooth_window = smooth_window
        self.smooth_iterations = smooth_iterations
        self.padding_mode = padding_mode
        
    def moving_average_filter(self, x, window_size):
        """均值滤波器实现"""
        # x: [B, T, C]
        B, T, C = x.shape
        
        # 转换为 [B*C, 1, T] 格式用于卷积
        x_reshaped = x.transpose(1, 2).reshape(B * C, 1, T)
        
        # 创建均值滤波核
        kernel = torch.ones(1, 1, window_size, device=x.device) / window_size
        
        # 边界填充
        padding = window_size // 2
        x_padded = F.pad(x_reshaped, (padding, padding), mode=self.padding_mode)
        
        # 应用卷积滤波
        smoothed = F.conv1d(x_padded, kernel)
        
        # 恢复原始形状
        smoothed = smoothed.reshape(B, C, T).transpose(1, 2)
        
        return smoothed
    
    def forward(self, x):
        """
        Args:
            x: [B, T, C] 输入时间序列
        Returns:
            smooth: [B, T, C] 平滑特征
            residual: [B, T, C] 突变特征
        """
        smooth = x.clone()
        
        # 多次平滑处理
        for i in range(self.smooth_iterations):
            smooth = self.moving_average_filter(smooth, self.smooth_window)
        
        # 计算残差
        residual = x - smooth
        
        return smooth, residual


class PatchEmbedding(nn.Module):
    """Patch嵌入层 - 基于TimeXer设计"""
    def __init__(self, patch_len, in_channels, d_model, norm_layer=None):
        super(PatchEmbedding, self).__init__()
        self.patch_len = patch_len
        self.in_channels = in_channels
        self.d_model = d_model
        
        # Patch投影
        self.proj = nn.Linear(patch_len * in_channels, d_model)
        self.norm = norm_layer(d_model) if norm_layer else nn.Identity()
        
    def forward(self, x):
        """
        Args:
            x: [B, T, C]
        Returns:
            patches: [B, num_patches, d_model]
        """
        B, T, C = x.shape
        
        # 创建patches
        num_patches = T // self.patch_len
        x = x[:, :num_patches * self.patch_len, :]  # 截断到patch整数倍
        x = x.reshape(B, num_patches, self.patch_len * C)
        
        # 投影到d_model维度
        x = self.proj(x)
        x = self.norm(x)
        
        return x


class TransformerEncoderLayer(nn.Module):
    """Transformer编码器层 - 基于TimeXer设计"""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        
        # 多头自注意力
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # 自注意力子层
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN子层
        x = self.norm2(x + self.ffn(x))
        
        return x


class CrossAttention(nn.Module):
    """交叉注意力模块"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(CrossAttention, self).__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key_value):
        """
        Args:
            query: [B, L_q, D] 查询序列
            key_value: [B, L_kv, D] 键值序列
        Returns:
            enhanced_query: [B, L_q, D] 增强后的查询序列
        """
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        enhanced = self.norm(query + self.dropout(attn_out))
        return enhanced


class SmoothBranch(nn.Module):
    """平滑分支 - 处理趋势特征"""
    def __init__(self, enc_in, d_model, patch_len, n_layers, n_heads, d_ff, dropout=0.1):
        super(SmoothBranch, self).__init__()
        
        # Patch嵌入
        self.patch_embed = PatchEmbedding(patch_len, enc_in, d_model, nn.LayerNorm)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, 512, d_model))
        
        # Transformer编码器层
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
    def forward(self, x):
        # Patch嵌入
        x = self.patch_embed(x)  # [B, num_patches, d_model]
        
        # 位置编码
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        
        # Transformer编码
        for layer in self.layers:
            x = layer(x)
            
        return x


class ResidualBranch(nn.Module):
    """突变分支 - 处理波动特征"""
    def __init__(self, enc_in, d_model, patch_len, n_layers, n_heads, d_ff, dropout=0.1):
        super(ResidualBranch, self).__init__()
        
        # Patch嵌入
        self.patch_embed = PatchEmbedding(patch_len, enc_in, d_model, nn.LayerNorm)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, 512, d_model))
        
        # Transformer编码器层
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
    def forward(self, x):
        # Patch嵌入
        x = self.patch_embed(x)  # [B, num_patches, d_model]
        
        # 位置编码
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        
        # Transformer编码
        for layer in self.layers:
            x = layer(x)
            
        return x


class CrossAttentionFusion(nn.Module):
    """交叉注意力融合模块"""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()
        
        # 双向交叉注意力
        self.smooth_to_residual = CrossAttention(d_model, n_heads, dropout)
        self.residual_to_smooth = CrossAttention(d_model, n_heads, dropout)
        
        # 特征融合投影
        self.fusion_proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, h_smooth, h_residual):
        """
        Args:
            h_smooth: [B, L_s, D] 平滑分支特征
            h_residual: [B, L_r, D] 突变分支特征
        Returns:
            fused: [B, L, D] 融合特征
        """
        # 时间维度对齐 - 使用较短的序列长度
        min_len = min(h_smooth.shape[1], h_residual.shape[1])
        h_smooth_aligned = h_smooth[:, :min_len, :]
        h_residual_aligned = h_residual[:, :min_len, :]
        
        # 双向交叉注意力
        h_smooth_enhanced = self.smooth_to_residual(h_smooth_aligned, h_residual_aligned)
        h_residual_enhanced = self.residual_to_smooth(h_residual_aligned, h_smooth_aligned)
        
        # 特征拼接和融合
        fused = torch.cat([h_smooth_enhanced, h_residual_enhanced], dim=-1)
        fused = self.fusion_proj(fused)
        fused = self.norm(fused)
        
        return fused


class Model(nn.Module):
    """
    SmoothCrossFormer: 平滑-突变双分支交叉注意力时间序列模型
    
    核心设计:
    1. 多次平滑分解: 将时间序列分解为平滑和突变特征
    2. 双分支处理: 平滑分支处理趋势，突变分支处理波动
    3. 交叉注意力融合: 双向信息交互增强特征表示
    4. TimeXer基础: 基于TimeXer的patch机制和Transformer架构
    """
    
    def __init__(self, configs):
        super(Model, self).__init__()
        
        # 基础配置
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        # 平滑分解参数
        self.smooth_window = getattr(configs, 'smooth_window', 7)
        self.smooth_iterations = getattr(configs, 'smooth_iterations', 3)
        
        # 分支架构参数
        self.d_model = getattr(configs, 'd_model', 256)
        self.smooth_patch_size = getattr(configs, 'smooth_patch_size', 32)
        self.residual_patch_size = getattr(configs, 'residual_patch_size', 8)
        self.smooth_layers = getattr(configs, 'smooth_layers', 4)
        self.residual_layers = getattr(configs, 'residual_layers', 6)
        self.n_heads = getattr(configs, 'n_heads', 8)
        self.d_ff = getattr(configs, 'd_ff', 512)
        self.dropout = getattr(configs, 'dropout', 0.1)
        
        # RevIN归一化
        self.revin = RevIN(self.enc_in, affine=True)
        
        # 多次平滑分解
        self.decomposition = MultiStageSmoothingDecomposition(
            self.smooth_window, self.smooth_iterations
        )
        
        # 双分支架构
        self.smooth_branch = SmoothBranch(
            self.enc_in, self.d_model, self.smooth_patch_size,
            self.smooth_layers, self.n_heads, self.d_ff, self.dropout
        )
        
        self.residual_branch = ResidualBranch(
            self.enc_in, self.d_model, self.residual_patch_size,
            self.residual_layers, self.n_heads, self.d_ff, self.dropout
        )
        
        # 交叉注意力融合
        self.cross_fusion = CrossAttentionFusion(self.d_model, self.n_heads, self.dropout)
        
        # 任务头
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            self.head = nn.Linear(self.d_model, self.pred_len * self.c_out)
        elif self.task_name in ['imputation', 'anomaly_detection']:
            self.head = nn.Linear(self.d_model, self.seq_len * self.c_out)
        elif self.task_name == 'classification':
            self.num_class = configs.num_class
            self.head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.d_model, self.num_class)
            )

    def _encode(self, x):
        """编码器: 平滑分解 + 双分支处理 + 交叉注意力融合"""
        # RevIN归一化
        x = self.revin(x, mode='norm')
        
        # 多次平滑分解
        x_smooth, x_residual = self.decomposition(x)
        
        # 双分支处理
        h_smooth = self.smooth_branch(x_smooth)
        h_residual = self.residual_branch(x_residual)
        
        # 交叉注意力融合
        h_fused = self.cross_fusion(h_smooth, h_residual)
        
        # 全局平均池化
        h_global = h_fused.mean(dim=1)  # [B, d_model]
        
        return h_global

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """预测任务"""
        B = x_enc.shape[0]
        h = self._encode(x_enc)
        out = self.head(h).view(B, self.pred_len, self.c_out)
        out = self.revin(out, mode='denorm')
        return out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        """填补任务"""
        B = x_enc.shape[0]
        h = self._encode(x_enc)
        out = self.head(h).view(B, self.seq_len, self.c_out)
        out = self.revin(out, mode='denorm')
        return out

    def anomaly_detection(self, x_enc):
        """异常检测任务"""
        B = x_enc.shape[0]
        h = self._encode(x_enc)
        out = self.head(h).view(B, self.seq_len, self.c_out)
        out = self.revin(out, mode='denorm')
        return out

    def classification(self, x_enc, x_mark_enc):
        """分类任务"""
        h = self._encode(x_enc)
        out = self.head(h)
        return out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """主前向传播"""
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        
        if self.task_name == 'imputation':
            return self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
        
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)
        
        if self.task_name == 'classification':
            return self.classification(x_enc, x_mark_enc)
        
        return None
