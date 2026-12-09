import torch
import torch.nn as nn
import torch.nn.functional as F
import os
class FFTDecomposition(nn.Module):
    def __init__(self, top_k=3, trend_kernel=25):
        """
        Args:
            top_k: 选取的主频数量
            trend_kernel: 平均池化窗口（必须是奇数）
        """
        super().__init__()
        self.top_k = top_k
        self.trend_kernel = trend_kernel

        # 用 avgpool 实现趋势提取
        self.avg_pool = nn.AvgPool1d(
            kernel_size=trend_kernel,
            stride=1,
            padding=trend_kernel // 2
        )

    def extract_trend(self, x):
        """
        x: (B, L, C)
        return: trend (B, L, C)
        """
        # AvgPool1d expects (B, C, L)
        x_perm = x.permute(0, 2, 1)
        trend = self.avg_pool(x_perm)
        trend = trend.permute(0, 2, 1)
        return trend

    def extract_seasonal(self, x):
        """
        x: (B, L, C) —— 已去趋势
        """
        B, L, C = x.shape

        # FFT
        xf = torch.fft.rfft(x, dim=1)  # (B, L//2+1, C)

        # 幅值
        amplitude = torch.abs(xf)

        # Top-K 频率索引（忽略0频）
        topk = torch.topk(amplitude[:, 1:, :], self.top_k, dim=1)
        indices = topk.indices + 1  # 补回偏移

        # 构造 mask
        mask = torch.zeros_like(xf, dtype=torch.bool)

        for k in range(self.top_k):
            idx = indices[:, k, :]  # (B, C)
            for b in range(B):
                for c in range(C):
                    mask[b, idx[b, c], c] = True

        # 保留共轭对称（关键！）
        mask[..., 0] = True  # 保留 DC 分量（可选）

        # 应用 mask
        xf_filtered = torch.zeros_like(xf)
        xf_filtered[mask] = xf[mask]

        # iFFT
        seasonal = torch.fft.irfft(xf_filtered, n=L, dim=1)

        return seasonal

    def forward(self, x):
        """
        x: (B, L, C)
        return:
            trend, seasonal, residual
        """
        # 1. 趋势
        trend = self.extract_trend(x)

        # 2. 去趋势
        detrended = x - trend

        # 3. 季节
        seasonal = self.extract_seasonal(detrended)

        # 4. 残差
        residual = x - trend - seasonal

        return trend, seasonal, residual
    



import os
import matplotlib.pyplot as plt


class DecompositionVisualizer:
    def __init__(self, save_dir="decomposition_plots"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def to_numpy(self, x):
        """
        自动处理 GPU tensor
        """
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        return x.numpy()

    def plot_single_channel(self, original, trend, seasonal, residual, channel_idx):
        # 转 numpy（关键！）
        original = self.to_numpy(original)
        trend = self.to_numpy(trend)
        seasonal = self.to_numpy(seasonal)
        residual = self.to_numpy(residual)

        plt.figure(figsize=(10, 8))

        plt.subplot(4, 1, 1)
        plt.plot(original)
        plt.title(f"Channel {channel_idx} - Original")

        plt.subplot(4, 1, 2)
        plt.plot(trend)
        plt.title("Trend")

        plt.subplot(4, 1, 3)
        plt.plot(seasonal)
        plt.title("Seasonal")

        plt.subplot(4, 1, 4)
        plt.plot(residual)
        plt.title("Residual")

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, f"channel_{channel_idx}.png")
        plt.savefig(save_path)
        plt.close()

    def visualize(self, x, trend, seasonal, residual):
        # 只取第一个 batch
        x = x[0]
        trend = trend[0]
        seasonal = seasonal[0]
        residual = residual[0]

        L, C = x.shape

        for c in range(C):
            self.plot_single_channel(
                original=x[:, c],
                trend=trend[:, c],
                seasonal=seasonal[:, c],
                residual=residual[:, c],
                channel_idx=c
            )

        print(f"Plots saved to: {self.save_dir}")