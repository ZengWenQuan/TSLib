import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionBlock(nn.Module):
    """Inception风格的时间序列卷积块"""
    
    def __init__(self, d_model, reduction_ratio=4):
        super().__init__()
        reduced_dim = d_model // reduction_ratio
        
        # 1x1 卷积分支
        self.branch1 = nn.Sequential(
            nn.Conv1d(d_model, reduced_dim, kernel_size=1),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU()
        )
        
        # 1x1 -> 3x1 卷积分支
        self.branch2 = nn.Sequential(
            nn.Conv1d(d_model, reduced_dim, kernel_size=1),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU(),
            nn.Conv1d(reduced_dim, reduced_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU()
        )
        
        # 1x1 -> 5x1 卷积分支
        self.branch3 = nn.Sequential(
            nn.Conv1d(d_model, reduced_dim, kernel_size=1),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU(),
            nn.Conv1d(reduced_dim, reduced_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU()
        )
        
        # 池化分支
        self.branch4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(d_model, reduced_dim, kernel_size=1),
            nn.BatchNorm1d(reduced_dim),
            nn.ReLU()
        )
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Conv1d(reduced_dim * 4, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model)
        )
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        # x: [B, L, D] -> [B, D, L]
        x = x.transpose(1, 2)
        
        # 四个分支并行处理
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        branch4_out = self.branch4(x)
        
        # 拼接所有分支
        concat_out = torch.cat([branch1_out, branch2_out, branch3_out, branch4_out], dim=1)
        
        # 输出投影
        output = self.output_proj(concat_out)
        
        # 残差连接
        output = output + x
        
        # [B, D, L] -> [B, L, D]
        output = output.transpose(1, 2)
        
        return self.dropout(output)


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    
    def __init__(self, d_model, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        
        # 深度卷积
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=padding, dilation=dilation, groups=d_model
        )
        
        # 点卷积
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        
        self.norm1 = nn.BatchNorm1d(d_model)
        self.norm2 = nn.BatchNorm1d(d_model)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        # x: [B, L, D] -> [B, D, L]
        x = x.transpose(1, 2)
        
        # 深度卷积
        out = self.depthwise(x)
        out = self.norm1(out)
        out = self.activation(out)
        
        # 点卷积
        out = self.pointwise(out)
        out = self.norm2(out)
        
        # 残差连接
        out = out + x
        
        # [B, D, L] -> [B, L, D]
        return out.transpose(1, 2)


class MultiScaleConvBlock(nn.Module):
    """多尺度卷积块"""
    
    def __init__(self, d_model, scales=[1, 2, 4], dropout=0.1):
        super().__init__()
        self.scales = scales
        
        # 多尺度卷积分支
        self.conv_branches = nn.ModuleList([
            DepthwiseSeparableConv(d_model, kernel_size=3, dilation=scale)
            for scale in scales
        ])
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Linear(d_model * len(scales), d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # 多尺度特征提取
        scale_features = []
        for conv_branch in self.conv_branches:
            scale_feat = conv_branch(x)
            scale_features.append(scale_feat)
        
        # 拼接多尺度特征
        concat_feat = torch.cat(scale_features, dim=-1)
        
        # 特征融合
        fused = self.fusion(concat_feat)
        
        # 残差连接和归一化
        output = self.norm(x + fused)
        
        return output


class ConvolutionalEncoder(nn.Module):
    """卷积编码器"""
    
    def __init__(self, d_model, num_layers=3, dropout=0.1):
        super().__init__()
        
        self.layers = nn.ModuleList([
            nn.Sequential(
                InceptionBlock(d_model),
                MultiScaleConvBlock(d_model, dropout=dropout)
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        
        return self.norm(x)
