import torch
import torch.nn as nn
import torch.nn.functional as F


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


class MLPBlock(nn.Module):
    """纯MLP块 - 替代Inception模块"""
    def __init__(self, d_model, expansion_factor=4, dropout=0.1):
        super(MLPBlock, self).__init__()
        
        hidden_dim = d_model * expansion_factor
        
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x: [B, T, C]
        residual = x
        x = self.mlp(x)
        x = self.norm(x + residual)
        return x


class MultiScaleMLP(nn.Module):
    """多尺度MLP模块 - 替代Inception的多尺度特征提取"""
    def __init__(self, d_model, scales=[1, 3, 5], dropout=0.1):
        super(MultiScaleMLP, self).__init__()
        
        self.scales = scales
        self.d_model = d_model
        
        # 多尺度分支 - 使用不同的感受野
        self.branches = nn.ModuleList()
        for scale in scales:
            # 每个分支都输出相同维度，便于后续处理
            branch = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.branches.append(branch)
        
        # 多尺度特征融合
        self.scale_fusion = nn.Sequential(
            nn.Linear(d_model * len(scales), d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        
    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        
        branch_outputs = []
        
        for i, (scale, branch) in enumerate(zip(self.scales, self.branches)):
            if scale == 1:
                # 直接处理
                out = branch(x)  # [B, T, d_model]
            else:
                # 时间窗口聚合 - 使用平均池化模拟大感受野
                # 对每个时间步，考虑其邻域的平均值
                padded_x = F.pad(x, (0, 0, scale//2, scale//2), mode='replicate')
                
                # 使用卷积实现滑动窗口平均
                kernel = torch.ones(1, 1, scale, device=x.device) / scale
                
                # 对每个特征维度分别处理
                averaged_features = []
                for c in range(C):
                    feature_c = padded_x[:, :, c:c+1].transpose(1, 2)  # [B, 1, T+padding]
                    avg_c = F.conv1d(feature_c, kernel, padding=0)  # [B, 1, T]
                    averaged_features.append(avg_c)
                
                averaged_x = torch.cat(averaged_features, dim=1).transpose(1, 2)  # [B, T, C]
                out = branch(averaged_x)  # [B, T, d_model]
            
            branch_outputs.append(out)
        
        # 拼接多尺度特征
        fused = torch.cat(branch_outputs, dim=-1)  # [B, T, d_model * len(scales)]
        
        # 特征融合 + 残差连接
        out = self.scale_fusion(fused) + x
        
        return out


class DownsampleMLP(nn.Module):
    """MLP下采样层 - 替代卷积下采样"""
    def __init__(self, in_dim, out_dim, downsample_ratio=2):
        super(DownsampleMLP, self).__init__()
        self.downsample_ratio = downsample_ratio
        
        # 下采样投影
        self.proj = nn.Sequential(
            nn.Linear(in_dim * downsample_ratio, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
        
    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        
        # 确保序列长度能被下采样比例整除
        new_T = T // self.downsample_ratio
        x = x[:, :new_T * self.downsample_ratio, :]
        
        # 重塑为下采样格式
        x = x.reshape(B, new_T, C * self.downsample_ratio)
        
        # MLP投影
        x = self.proj(x)  # [B, new_T, out_dim]
        
        return x


class UpsampleMLP(nn.Module):
    """MLP上采样层 - 替代转置卷积"""
    def __init__(self, in_dim, out_dim, upsample_ratio=2):
        super(UpsampleMLP, self).__init__()
        self.upsample_ratio = upsample_ratio
        
        # 上采样投影
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim * upsample_ratio),
            nn.LayerNorm(out_dim * upsample_ratio),
            nn.ReLU()
        )
        
    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        
        # MLP投影
        x = self.proj(x)  # [B, T, out_dim * upsample_ratio]
        
        # 重塑为上采样格式
        x = x.reshape(B, T * self.upsample_ratio, -1)  # [B, T * upsample_ratio, out_dim]
        
        return x


class FeatureEnhancementMLP(nn.Module):
    """MLP特征增强模块"""
    def __init__(self, d_model, expansion_factor=2, dropout=0.1):
        super(FeatureEnhancementMLP, self).__init__()
        
        hidden_dim = d_model * expansion_factor
        
        self.enhance = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        residual = x
        x = self.enhance(x)
        x = self.norm(x + residual)
        return x


class PredictionHead(nn.Module):
    """预测头"""
    def __init__(self, in_channels, pred_len, c_out, hidden_dim=256, dropout=0.1):
        super(PredictionHead, self).__init__()
        self.pred_len = pred_len
        self.c_out = c_out
        
        self.head = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len * c_out)
        )
        
    def forward(self, x):
        # 全局平均池化
        x = x.mean(dim=1)  # [B, T, C] → [B, C]
        
        # 预测
        out = self.head(x)  # [B, pred_len * c_out]
        out = out.view(-1, self.pred_len, self.c_out)  # [B, pred_len, c_out]
        
        return out


class PyramidMLPExtractor(nn.Module):
    """纯MLP金字塔特征提取器"""
    def __init__(self, enc_in, feature_dims=[128, 256, 512, 1024], downsample_ratios=[2, 2, 2, 2]):
        super(PyramidMLPExtractor, self).__init__()
        
        self.num_levels = len(feature_dims)
        
        # 输入投影
        self.input_proj = nn.Linear(enc_in, feature_dims[0])
        
        # 自底向上特征提取
        self.mlp_blocks = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        in_dim = feature_dims[0]
        for i in range(self.num_levels):
            # 多尺度MLP块
            self.mlp_blocks.append(MultiScaleMLP(in_dim))
            
            # 下采样层 (除了最后一层)
            if i < self.num_levels - 1:
                self.downsample_layers.append(
                    DownsampleMLP(feature_dims[i], feature_dims[i+1], downsample_ratios[i])
                )
                in_dim = feature_dims[i+1]
        
        # 自顶向下特征增强
        self.upsample_layers = nn.ModuleList()
        self.enhance_layers = nn.ModuleList()
        
        for i in range(self.num_levels - 1, 0, -1):
            # 上采样层
            self.upsample_layers.append(
                UpsampleMLP(feature_dims[i], feature_dims[i-1], downsample_ratios[i-1])
            )
            # 特征增强层
            self.enhance_layers.append(FeatureEnhancementMLP(feature_dims[i-1]))
    
    def forward(self, x):
        # 输入投影
        x = self.input_proj(x)  # [B, T, feature_dims[0]]
        
        # 自底向上特征提取
        features = []
        current = x
        
        for i in range(self.num_levels):
            # 多尺度MLP特征提取
            current = self.mlp_blocks[i](current)
            features.append(current)
            
            # 下采样 (除了最后一层)
            if i < self.num_levels - 1:
                current = self.downsample_layers[i](current)
        
        # 自顶向下特征增强
        enhanced_features = [features[-1]]  # 顶层特征不变
        
        for i in range(len(self.upsample_layers)):
            # 上采样高层特征
            upsampled = self.upsample_layers[i](enhanced_features[-1])
            
            # 与对应低层特征融合
            low_level_idx = self.num_levels - 2 - i
            
            # 对齐序列长度
            if upsampled.shape[1] != features[low_level_idx].shape[1]:
                target_len = features[low_level_idx].shape[1]
                upsampled = upsampled[:, :target_len, :]
            
            fused = features[low_level_idx] + upsampled
            
            # 特征增强
            enhanced = self.enhance_layers[i](fused)
            enhanced_features.append(enhanced)
        
        # 反转顺序，使索引0对应最低层
        enhanced_features.reverse()
        
        return enhanced_features


class Model(nn.Module):
    """
    PyramidTimeNet: 纯MLP金字塔特征渐进式时间序列预测模型
    
    核心设计:
    1. 纯MLP架构 - 完全移除卷积操作
    2. 多尺度MLP - 使用时间窗口模拟多尺度感受野
    3. MLP金字塔 - MLP下采样/上采样构建特征金字塔
    4. 渐进式预测 - 从粗粒度到细粒度的多层预测
    """
    
    def __init__(self, configs):
        super(Model, self).__init__()
        
        # 基础配置
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        # 金字塔参数
        self.pyramid_levels = getattr(configs, 'pyramid_levels', 4)
        feature_dims_str = getattr(configs, 'feature_dims', '[128,256,512,1024]')
        downsample_ratios_str = getattr(configs, 'downsample_ratios', '[2,2,2,2]')
        level_weights_str = getattr(configs, 'level_weights', '[1.0,0.8,0.6,0.4]')
        
        # 解析字符串参数
        import ast
        self.feature_dims = ast.literal_eval(feature_dims_str) if isinstance(feature_dims_str, str) else feature_dims_str
        self.downsample_ratios = ast.literal_eval(downsample_ratios_str) if isinstance(downsample_ratios_str, str) else downsample_ratios_str
        self.level_weights = ast.literal_eval(level_weights_str) if isinstance(level_weights_str, str) else level_weights_str
        
        # 预测头参数
        self.head_hidden_dim = getattr(configs, 'head_hidden_dim', 256)
        self.head_dropout = getattr(configs, 'head_dropout', 0.1)
        
        # 损失权重
        self.consistency_weight = getattr(configs, 'consistency_weight', 0.2)
        
        # RevIN归一化
        self.revin = RevIN(self.enc_in, affine=True)
        
        # 纯MLP金字塔特征提取器
        self.pyramid_extractor = PyramidMLPExtractor(
            self.enc_in, self.feature_dims, self.downsample_ratios
        )
        
        # 渐进式预测头
        self.prediction_heads = nn.ModuleList()
        for i in range(self.pyramid_levels):
            # 计算输入特征维度 (累积特征)
            input_dim = sum(self.feature_dims[j] for j in range(i, self.pyramid_levels))
            
            if self.task_name in ['long_term_forecast', 'short_term_forecast']:
                head = PredictionHead(input_dim, self.pred_len, self.c_out, 
                                    self.head_hidden_dim, self.head_dropout)
            elif self.task_name in ['imputation', 'anomaly_detection']:
                head = PredictionHead(input_dim, self.seq_len, self.c_out,
                                    self.head_hidden_dim, self.head_dropout)
            elif self.task_name == 'classification':
                self.num_class = configs.num_class
                head = nn.Sequential(
                    nn.AdaptiveAvgPool1d(1),
                    nn.Flatten(),
                    nn.Linear(input_dim, self.head_hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(self.head_dropout),
                    nn.Linear(self.head_hidden_dim, self.num_class)
                )
            
            self.prediction_heads.append(head)
        
        # 存储多层预测结果 (用于计算多层次损失)
        self.multi_level_predictions = None

    def _encode(self, x):
        """特征编码"""
        # RevIN归一化
        x = self.revin(x, mode='norm')
        
        # MLP金字塔特征提取
        pyramid_features = self.pyramid_extractor(x)
        
        return pyramid_features

    def _progressive_predict(self, pyramid_features):
        """渐进式预测"""
        predictions = []
        
        # 从顶层到底层渐进预测
        for i in range(self.pyramid_levels):
            # 累积特征: 从当前层到顶层的所有特征
            accumulated_features = []
            for j in range(i, self.pyramid_levels):
                # 对齐序列长度到当前层
                target_len = pyramid_features[i].shape[1]
                if pyramid_features[j].shape[1] != target_len:
                    # 线性插值对齐长度
                    feature_j = pyramid_features[j].transpose(1, 2)  # [B, C, T]
                    feature_j = F.interpolate(feature_j, size=target_len, mode='linear', align_corners=False)
                    feature_j = feature_j.transpose(1, 2)  # [B, T, C]
                else:
                    feature_j = pyramid_features[j]
                
                accumulated_features.append(feature_j)
            
            # 拼接累积特征
            fused_features = torch.cat(accumulated_features, dim=-1)  # [B, T, sum(C)]
            
            # 预测
            pred = self.prediction_heads[i](fused_features)
            predictions.append(pred)
        
        return predictions

    def compute_multi_level_loss(self, predictions, target):
        """计算多层次损失"""
        if not self.training or predictions is None:
            return 0.0
        
        total_loss = 0.0
        
        # 各层预测损失
        for i, pred in enumerate(predictions):
            weight = self.level_weights[i] if i < len(self.level_weights) else 1.0
            level_loss = F.mse_loss(pred, target)
            total_loss += weight * level_loss
        
        # 一致性损失: 相邻层预测应该渐进改善
        consistency_loss = 0.0
        for i in range(len(predictions) - 1):
            consistency_loss += F.mse_loss(predictions[i], predictions[i+1])
        
        total_loss += self.consistency_weight * consistency_loss
        
        return total_loss

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """预测任务"""
        # 特征编码
        pyramid_features = self._encode(x_enc)
        
        # 渐进式预测
        predictions = self._progressive_predict(pyramid_features)
        
        # 存储多层预测 (用于损失计算)
        if self.training:
            self.multi_level_predictions = predictions
        
        # 返回最精细的预测 (第一层)
        final_pred = predictions[0]
        final_pred = self.revin(final_pred, mode='denorm')
        
        return final_pred

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        """填补任务"""
        pyramid_features = self._encode(x_enc)
        predictions = self._progressive_predict(pyramid_features)
        
        if self.training:
            self.multi_level_predictions = predictions
        
        final_pred = predictions[0]
        final_pred = self.revin(final_pred, mode='denorm')
        
        return final_pred

    def anomaly_detection(self, x_enc):
        """异常检测任务"""
        pyramid_features = self._encode(x_enc)
        predictions = self._progressive_predict(pyramid_features)
        
        if self.training:
            self.multi_level_predictions = predictions
        
        final_pred = predictions[0]
        final_pred = self.revin(final_pred, mode='denorm')
        
        return final_pred

    def classification(self, x_enc, x_mark_enc):
        """分类任务"""
        pyramid_features = self._encode(x_enc)
        
        # 分类任务只使用最终预测
        accumulated_features = []
        for feature in pyramid_features:
            # 全局平均池化
            pooled = feature.mean(dim=1)  # [B, C]
            accumulated_features.append(pooled)
        
        fused_features = torch.cat(accumulated_features, dim=-1)  # [B, sum(C)]
        
        # 分类预测
        logits = self.prediction_heads[0](fused_features.unsqueeze(1)).squeeze(1)
        
        return logits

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
