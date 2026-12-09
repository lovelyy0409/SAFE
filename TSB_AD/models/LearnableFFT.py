import torch
from torch import nn


class LearnableTopKFFT(nn.Module):
    def __init__(
        self,
        seq_len,
        feature_size,
        top_k=3,
        exclude_dc=False,
        amp_strength=0,
        phase_strength=0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.feature_size = feature_size
        self.top_k = top_k
        self.exclude_dc = exclude_dc
        self.amp_strength = amp_strength
        self.phase_strength = phase_strength

        n_freq = seq_len // 2 + 1

        # 初始化为 0，所以一开始等价于原始 top-k FFT
        self.amp_delta = nn.Parameter(torch.zeros(1, n_freq, feature_size))
        self.phase_delta = nn.Parameter(torch.zeros(1, n_freq, feature_size))

    def forward(self, x):
        # x: [B, L, C]
        if x.dim() != 3:
            raise ValueError(f"LearnableTopKFFT expects [B, L, C], got {x.shape}")

        B, L, C = x.shape
        x_fft = torch.fft.rfft(x, dim=1)
        F = x_fft.shape[1]

        amp = x_fft.detach().abs()

        if self.exclude_dc:
            amp = amp.clone()
            amp[:, 0, :] = float("-inf")
            k = min(self.top_k, F - 1)
        else:
            k = min(self.top_k, F)

        _, topk_indices = torch.topk(
            amp,
            k=k,
            dim=1,
            largest=True,
            sorted=True,
        )

        hard_mask = x_fft.real.new_zeros(B, F, C)
        hard_mask.scatter_(dim=1, index=topk_indices, value=1.0)

        amp_scale = 1.0 + self.amp_strength * torch.tanh(
            self.amp_delta[:, :F, :C]
        )

        phase_shift = self.phase_strength * torch.tanh(
            self.phase_delta[:, :F, :C]
        )

        phase_rot = torch.polar(
            torch.ones_like(phase_shift),
            phase_shift,
        ).to(dtype=x_fft.dtype)

        low_fft = (
            x_fft
            * hard_mask.to(dtype=x_fft.dtype)
            * amp_scale.to(dtype=x_fft.dtype)
            * phase_rot
        )

        low = torch.fft.irfft(low_fft, n=L, dim=1)
        high = x - low

        return low, high