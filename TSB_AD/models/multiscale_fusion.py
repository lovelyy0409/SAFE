import torch
import torch.nn as nn
import torch.nn.functional as F
# ==== Multi-Scale building blocks ====
class AntiAlias1D(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.channels = channels
        self.pad = kernel_size // 2
        k = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
        k = (k / k.sum()).view(1, 1, -1)
        self.register_buffer("kernel", k)

    def forward(self, x):  # x: [B,C,T]
        w = self.kernel.expand(self.channels, 1, -1)      # [C,1,K]
        return F.conv1d(x, w, padding=self.pad, groups=self.channels)
    
    
class Pyramid(nn.Module):
    """
    固定多尺度金字塔：
      - 下采样：AvgPool1d
      - 上采样：线性插值
    """
    def __init__(self, scales=(1, 2, 4)):
        super().__init__()
        self.scales = tuple(scales)

    def down(self, x: torch.Tensor, s: int) -> torch.Tensor:
        # x: [B, D, T] -> [B, D, ceil(T/s)]
        if s == 1:
            return x
        return F.avg_pool1d(x, kernel_size=s, stride=s, ceil_mode=True)

    def up(self, x: torch.Tensor, T_target: int, s: int) -> torch.Tensor:
        # x: [B, D, T_s] -> [B, D, T_target]
        if s == 1:
            return x
        return F.interpolate(x, size=T_target, mode='linear', align_corners=False)

class Pyramid1D(nn.Module):
    """
    固定多尺度金字塔：
      - 下采样：AvgPool1d
      - 上采样：线性插值
    """

    def __init__(self, scales=(1, 2, 4)):
        super().__init__()
        if len(scales) == 0:
            raise ValueError("scales must not be empty.")
        self.scales = tuple(int(s) for s in scales)
        if any(s <= 0 for s in self.scales):
            raise ValueError("all scales must be positive integers.")

    def down(self, x: torch.Tensor, s: int) -> torch.Tensor:
        # x: [B, D, T] -> [B, D, ceil(T/s)]
        if s == 1:
            return x
        return F.avg_pool1d(x, kernel_size=s, stride=s, ceil_mode=True)

    def up(self, x: torch.Tensor, t_target: int, s: int) -> torch.Tensor:
        # x: [B, D, T_s] -> [B, D, T_target]
        if s == 1:
            return x
        return F.interpolate(x, size=t_target, mode="linear", align_corners=False)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, D, T]
        Returns:
            x_ms: list[Tensor], 每个尺度上采样回 [B, D, T]
        """
        b, d, t = x.shape
        del b, d
        x_ms = []
        for s in self.scales:
            xs = self.down(x, s)
            xu = self.up(xs, t, s)
            x_ms.append(xu)
        return x_ms
