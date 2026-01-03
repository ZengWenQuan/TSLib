"""
SimilarityAdaptiveTimeXer: 基于相邻相似度自适应Patch的TimeXer模型
使用GSTE实现可微分的离散选择
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from layers.SimilarityAdaptivePatch import SimilarityAdaptivePatch


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class AdaptiveEnEmbedding(nn.Module):
    """使用自适应Patch的编码器嵌入"""
    def __init__(self, n_vars, d_model, seq_len, small_patch_len, max_merge, 
                 overlap_rate, threshold, sim_hidden_dim, sim_num_layers,
                 agg_method, use_gste, gste_temperature, gste_min_temp,
                 gste_anneal_rate, force_right_bias, dropout):
        super().__init__()
        
        self.n_vars = n_vars
        self.d_model = d_model
        
        # 自适应Patch模块
        self.adaptive_patch = SimilarityAdaptivePatch(
            seq_len=seq_len,
            c_in=1,  # 每个变量单独处理
            small_patch_len=small_patch_len,
            max_merge=max_merge,
            d_model=d_model,
            overlap_rate=overlap_rate,
            threshold=threshold,
            sim_hidden_dim=sim_hidden_dim,
            sim_num_layers=sim_num_layers,
            agg_method=agg_method,
            use_gste=use_gste,
            gste_temperature=gste_temperature,
            gste_min_temp=gste_min_temp,
            gste_anneal_rate=gste_anneal_rate,
            force_right_bias=force_right_bias
        )

        self.num_patches = self.adaptive_patch.num_big_patches
        
        # 全局token
        self.glb_token = nn.Parameter(torch.randn(1, n_vars, 1, d_model))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        x: [B, n_vars, L] 输入序列
        返回: [B*n_vars, num_patches+1, d_model], n_vars
        """
        B, n_vars, L = x.shape
        
        # 对每个变量应用自适应patch
        # x: [B, n_vars, L] -> [B*n_vars, L, 1]
        x = x.reshape(B * n_vars, L, 1)
        
        # 自适应patch: [B*n_vars, L, 1] -> [B*n_vars, M, d_model]
        x = self.adaptive_patch(x)
        
        # reshape回 [B, n_vars, M, d_model]
        x = x.reshape(B, n_vars, -1, self.d_model)
        
        # 添加全局token
        glb = self.glb_token.repeat(B, 1, 1, 1)  # [B, n_vars, 1, d_model]
        x = torch.cat([x, glb], dim=2)  # [B, n_vars, M+1, d_model]
        
        # reshape为 [B*n_vars, M+1, d_model]
        x = x.reshape(B * n_vars, -1, self.d_model)
        
        return self.dropout(x), n_vars
    
    def anneal_temperature(self):
        self.adaptive_patch.anneal_temperature()
    
    @property
    def current_temperature(self):
        return self.adaptive_patch.current_temperature


class Encoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)
        if self.norm is not None:
            x = self.norm(x)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        B, L, D = cross.shape
        x = x + self.dropout(self.self_attention(
            x, x, x, attn_mask=x_mask, tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x_glb_ori = x[:, -1, :].unsqueeze(1)
        x_glb = torch.reshape(x_glb_ori, (B, -1, D))
        x_glb_attn = self.dropout(self.cross_attention(
            x_glb, cross, cross, attn_mask=cross_mask, tau=tau, delta=delta
        )[0])
        x_glb_attn = torch.reshape(x_glb_attn,
                                   (x_glb_attn.shape[0] * x_glb_attn.shape[1], x_glb_attn.shape[2])).unsqueeze(1)
        x_glb = x_glb_ori + x_glb_attn
        x_glb = self.norm2(x_glb)

        y = x = torch.cat([x[:, :-1, :], x_glb], dim=1)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Model(nn.Module):
    """
    SimilarityAdaptiveTimeXer: 基于相邻相似度自适应Patch的TimeXer
    """
    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.features = configs.features
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        
        # 自适应patch参数
        self.small_patch_len = configs.small_patch_len
        self.max_merge = configs.max_merge
        
        self.n_vars = 1 if configs.features == 'MS' else configs.enc_in
        
        # 自适应Patch嵌入
        self.en_embedding = AdaptiveEnEmbedding(
            n_vars=self.n_vars,
            d_model=configs.d_model,
            seq_len=configs.seq_len,
            small_patch_len=configs.small_patch_len,
            max_merge=configs.max_merge,
            overlap_rate=getattr(configs, 'overlap_rate', 0.5),
            threshold=getattr(configs, 'similarity_threshold', 0.5),
            sim_hidden_dim=getattr(configs, 'sim_hidden_dim', 64),
            sim_num_layers=getattr(configs, 'sim_num_layers', 2),
            agg_method=getattr(configs, 'agg_method', 'weighted_sum'),
            use_gste=bool(getattr(configs, 'use_gste', 1)),
            gste_temperature=getattr(configs, 'gste_temperature', 1.0),
            gste_min_temp=getattr(configs, 'gste_min_temp', 0.1),
            gste_anneal_rate=getattr(configs, 'gste_anneal_rate', 0.99),
            force_right_bias=getattr(configs, 'force_right_bias', 0.1),
            dropout=configs.dropout
        )
        
        # 外生变量嵌入
        self.ex_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        
        # 计算patch数量
        self.patch_num = self.en_embedding.num_patches
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )
        
        # 预测头
        self.head_nf = configs.d_model * (self.patch_num + 1)
        self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                head_dropout=configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """单变量预测"""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        # 内生变量嵌入 (只用最后一个变量)
        en_embed, n_vars = self.en_embedding(x_enc[:, :, -1].unsqueeze(-1).permute(0, 2, 1))
        # 外生变量嵌入
        ex_embed = self.ex_embedding(x_enc[:, :, :-1], x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, -1:].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out


    def forecast_multi(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """多变量预测"""
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        _, _, N = x_enc.shape

        # 内生变量嵌入 (所有变量)
        en_embed, n_vars = self.en_embedding(x_enc.permute(0, 2, 1))
        # 外生变量嵌入
        ex_embed = self.ex_embedding(x_enc, x_mark_enc)

        enc_out = self.encoder(en_embed, ex_embed)
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)

        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            if self.features == 'M':
                dec_out = self.forecast_multi(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]
            else:
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
                return dec_out[:, -self.pred_len:, :]
        return None
    
    def anneal_temperature(self):
        """温度退火，每个epoch调用"""
        self.en_embedding.anneal_temperature()
    
    @property
    def current_temperature(self):
        return self.en_embedding.current_temperature
