import math

import torch
import torch.nn as nn

from data_provider.data_factory import data_provider
from layers.RevIN import RevIN


class FourierFilter(nn.Module):
    def __init__(self, mask_spectrum):
        super().__init__()
        self.register_buffer("mask_spectrum", mask_spectrum.long())

    def forward(self, x):
        xf = torch.fft.rfft(x, dim=1)
        mask = torch.ones_like(xf)
        mask[:, self.mask_spectrum, :] = 0
        x_var = torch.fft.irfft(xf * mask, n=x.size(1), dim=1)
        x_inv = x - x_var
        return x_var, x_inv


class Date2Vec(nn.Module):
    def __init__(self, in_features, out_features, d_features, d_mark):
        super().__init__()
        self.out_features = out_features
        self.w0 = nn.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.Parameter(torch.randn(d_features, 1, 1, 1))
        self.w = nn.Parameter(torch.randn(in_features, out_features - 1))
        nn.init.uniform_(self.w, 0, 2 * torch.pi)
        self.b = nn.Parameter(torch.randn(d_features, 1, 1, out_features - 1))
        self.w_transform_t = nn.Parameter(torch.randn(d_mark, d_features), requires_grad=True)
        self.w_transform_s = nn.Parameter(torch.randn(d_mark, d_features), requires_grad=True)

    def forward(self, data, tau):
        _, d_feature, _ = data.shape
        tau = tau.unsqueeze(-1).repeat(1, 1, 1, d_feature)
        tau = tau.transpose(1, -1)
        mark = tau.shape[-1]

        w_trend = torch.matmul(data, self.w0).unsqueeze(-2)
        w_season = torch.matmul(data, self.w).unsqueeze(-2)
        w_trend = w_trend.unsqueeze(2).repeat(1, 1, mark, 1, 1)
        w_season = w_season.unsqueeze(2).repeat(1, 1, mark, 1, 1)
        tau = tau.unsqueeze(2).transpose(2, -1)

        v2 = torch.matmul(tau, w_trend) + self.b0
        v1 = torch.sin(torch.matmul(tau, w_season) + self.b)
        return torch.cat([torch.mean(v2, dim=2), torch.mean(v1, dim=2)], -1)


class FusionBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.dropout = nn.Dropout(configs.dropout)
        self.activation = nn.GELU()
        self.conv1 = nn.Conv1d(in_channels=configs.d_feature, out_channels=configs.d_model, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=configs.d_model, out_channels=configs.d_feature, kernel_size=1)
        self.norm1 = nn.BatchNorm1d(configs.d_feature)
        self.norm2 = nn.BatchNorm1d(configs.d_feature)

        patch_num = int((configs.pred_len - configs.patch_len) / configs.stride + 1) + 1
        self.linear_out = nn.Linear(patch_num * configs.patch_len, configs.pred_len)

    def forward(self, x, x_date, y_date):
        _, _, _, k = x_date.shape
        scale = 1.0 / math.sqrt(k)
        scores = torch.einsum("bldk,bodk->bdlo", x_date, y_date)
        attn = torch.softmax(scale * scores, dim=-2)
        value = torch.einsum("bdnl,bdnp->bdpl", x, attn)

        bsz, d_feature, _, _ = value.shape
        x = value.reshape(bsz, d_feature, -1)
        x = self.linear_out(x)
        y = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y)))
        y = self.dropout(self.conv2(y))
        return self.norm2(x + y).transpose(-1, -2)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.d_feature = getattr(configs, "d_feature", configs.enc_in)
        self.d_model = configs.d_model

        self.all_linear = nn.Linear(self.seq_len, self.d_model)
        self.season_linear = nn.Linear(self.seq_len, self.d_model)
        self.trend_linear_decoder = nn.Linear(self.d_model, self.pred_len)
        self.project = nn.Linear(self.d_model, self.pred_len)

        k_init = torch.randn(self.d_model, self.d_model)
        u, _, v = torch.svd(k_init)
        self.K = nn.Linear(self.d_model, self.d_model, bias=False)
        self.K.weight.data = torch.mm(u, v.t())

        self.linear_t = nn.Linear(self.seq_len, self.d_model)
        self.linear_t_out = nn.Linear(self.d_model, self.seq_len)
        self.revin = RevIN(self.d_feature, affine=True, subtract_last=False)
        self.date2vec = Date2Vec(
            self.d_model,
            configs.T2V_outmodel,
            self.d_feature,
            d_mark=configs.d_mark,
        )
        self.fusion = FusionBlock(configs)
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.disentanglement = FourierFilter(self._get_mask_spectrum(configs))

        self.bn_inv = nn.BatchNorm1d(self.d_model)
        self.bn_var = nn.BatchNorm1d(self.d_feature)
        self.bn_pred = nn.BatchNorm1d(self.d_feature)

    def _get_mask_spectrum(self, configs):
        train_data, train_loader = data_provider(configs, "train")
        amps = 0.0
        for batch in train_loader:
            lookback_window = batch[0]
            amps += torch.fft.rfft(lookback_window, dim=1).abs().mean(dim=0).mean(dim=1)
        alpha = getattr(configs, "d2v_alpha", 0.2)
        top_k = max(1, int(amps.shape[0] * alpha))
        return amps.topk(top_k).indices

    def _do_patching(self, z):
        z = nn.functional.pad(z, (0, self.stride))
        return z.unfold(dimension=-1, size=self.patch_len, step=self.stride)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = self.revin(x_enc, "norm")
        x_var, x_inv = self.disentanglement(x_enc)

        trend_output = self.all_linear(x_inv.permute(0, 2, 1)).permute(0, 2, 1)
        season_output = self.season_linear(x_inv.permute(0, 2, 1)).permute(0, 2, 1)
        encoder_output = self.bn_inv(trend_output + season_output)
        y_inv = self.K(encoder_output.transpose(-1, -2)).transpose(-1, -2)
        y_inv = self.project(y_inv.permute(0, 2, 1)).permute(0, 2, 1)

        d2v_input = torch.cat((x_mark_enc, x_mark_dec[:, -self.pred_len:, :]), dim=-2)
        d2v_input = d2v_input.transpose(-1, -2)
        t_history = self.linear_t(d2v_input[:, :, :self.seq_len])
        d2v_input = torch.cat([t_history, d2v_input[:, :, -self.pred_len:]], dim=-1)

        all_output_var = self.all_linear(x_var.permute(0, 2, 1))
        season_output_var = self.season_linear(x_var.permute(0, 2, 1))
        trend_output_var = self.trend_linear_decoder(all_output_var - season_output_var).transpose(-1, -2)
        encoder_output_var = self.bn_var(season_output_var)

        d2v_output = self.date2vec(encoder_output_var, d2v_input).permute(0, 2, 1, 3)
        d2v_x_date = d2v_output[:, :self.d_model, :, :]
        d2v_x_date = self.linear_t_out(d2v_x_date.transpose(1, -1)).transpose(1, -1)
        d2v_y_date = d2v_output[:, -self.pred_len:, :, :]

        x_var = self._do_patching(x_var.transpose(-1, 1))
        d2v_x_date = self._do_patching(d2v_x_date.transpose(1, -1))
        d2v_y_date = self._do_patching(d2v_y_date.transpose(1, -1))

        bsz, k, d_feature, patch_num, patch_len = d2v_x_date.shape
        d2v_x_date = d2v_x_date.reshape(bsz, patch_num, d_feature, patch_len * k)
        bsz, k, d_feature, patch_num, patch_len = d2v_y_date.shape
        d2v_y_date = d2v_y_date.reshape(bsz, patch_num, d_feature, patch_len * k)

        prediction_var = self.fusion(x_var, d2v_x_date, d2v_y_date)
        prediction = prediction_var + y_inv + trend_output_var
        prediction = self.bn_pred(prediction.transpose(-1, -2)).transpose(-1, -2)
        return self.revin(prediction, "denorm")
