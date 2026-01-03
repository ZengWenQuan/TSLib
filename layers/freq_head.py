import torch
import torch.nn as nn


class LowFreqFFT(nn.Module):
    """
    轻量低频 FFT 辅助模块。
    输入: [B, L, D]，输出同形状（保留低频能量）。
    """

    def __init__(self, d_model: int, k: int = 16, dropout: float = 0.1):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(k, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, L, D] -> 频域
        freq = torch.fft.rfft(x, dim=1)
        mag = torch.abs(freq)  # [B, L/2+1, D]
        topk = mag[:, : self.k, :]  # 低频
        # 压缩到通道维度
        squeezed = self.proj(topk.transpose(1, 2))  # [B, D, k] -> [B, D, d_model]
        squeezed = squeezed.transpose(1, 2)  # [B, L', D]
        squeezed = squeezed.mean(dim=1, keepdim=True)  # 全局低频摘要
        # broadcast 回原长度
        out = squeezed.expand(-1, x.size(1), -1)
        return self.dropout(out)

