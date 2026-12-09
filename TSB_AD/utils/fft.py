import torch


def fft_topk_decompose(x, k=3, dim=1, exclude_dc=False):
    """
    使用 FFT 提取时间序列中的 top-k 频域分量，并返回：
    1. top-k 频率重构序列
    2. 原序列减去 top-k 后的剩余序列

    参数
    ----
    x : torch.Tensor
        输入时间序列，shape 为 [B, L, C]
    k : int
        保留幅值最大的 k 个频率
    dim : int
        做 FFT 的维度。对于 BLC 输入，时间维是 dim=1
    exclude_dc : bool
        是否排除直流分量，也就是频率 0。
        如果 True，则 top-k 不会选择均值项。

    返回
    ----
    x_topk : torch.Tensor
        top-k 频率分量 iFFT 回来的序列，shape [B, L, C]
    x_residual : torch.Tensor
        原序列减去 top-k 重构后的剩余序列，shape [B, L, C]
    topk_indices : torch.Tensor
        被选择的频率索引，shape [B, k, C]
    """

    assert x.dim() == 3, "输入 x 应该是 [B, L, C]"

    B, L, C = x.shape

    # 对时间维做 rFFT
    # x_fft shape: [B, F, C]
    # 其中 F = L // 2 + 1
    x_fft = torch.fft.rfft(x, dim=dim)

    # 计算频域幅值
    amp = torch.abs(x_fft)

    # 是否排除 DC 分量，也就是第 0 个频率
    if exclude_dc:
        amp_for_topk = amp.clone()
        amp_for_topk[:, 0, :] = -1
    else:
        amp_for_topk = amp

    F = x_fft.shape[dim]
    k = min(k, F)

    # 沿频率维度选择 top-k
    # topk_indices shape: [B, k, C]
    _, topk_indices = torch.topk(
        amp_for_topk,
        k=k,
        dim=dim,
        largest=True,
        sorted=True
    )

    # 构造频域 mask
    mask = torch.zeros_like(x_fft, dtype=torch.bool)

    # 在 top-k 频率位置置 True
    mask.scatter_(dim=dim, index=topk_indices, value=True)

    # 只保留 top-k 频率，其余频率置 0
    x_fft_topk = torch.zeros_like(x_fft)
    x_fft_topk[mask] = x_fft[mask]

    # iFFT 回到时域
    x_topk = torch.fft.irfft(x_fft_topk, n=L, dim=dim)

    # 剩余部分
    x_residual = x - x_topk

    return x_topk, x_residual