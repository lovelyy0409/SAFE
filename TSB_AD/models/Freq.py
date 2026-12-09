import torch
import torch.nn as nn


class RecurrentCycle(nn.Module):
    def __init__(self, cycle_len, channel_size):
        super().__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        offsets = torch.arange(length, device=index.device).view(1, -1)
        gather_index = (index.view(-1, 1) + offsets) % self.cycle_len
        return self.data[gather_index]


class Freq(nn.Module):
    def __init__(self, seq_len, pred_len, feature_size, seg_window, seg_stride, device, win_type):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = feature_size
        self.cycle_len = 8
        self.use_revin = True

        self.seg_window = seg_window
        self.seg_stride = seg_stride
        self.seg_num = (self.seq_len - self.seg_window) // self.seg_stride + 1

        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)
        self.Tweight = nn.Parameter(
            torch.ones(self.seg_num, self.seq_len // 2 + 1) / self.seg_num,
            requires_grad=True,
        )
        self.seg_layer = TimeSeg(
            input_len=self.seq_len,
            pred_len=self.pred_len,
            window_size=self.seg_window,
            stride=self.seg_stride,
            hidden_dim=128,
            window_type=win_type,
            device=device,
        )

    def forward(self, x, cycle_index):
        # x: [B, L, C], cycle_index: [B]
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        x_period = self.cycleQueue(cycle_index, self.seq_len)
        x = x - x_period

        y = self.seg_layer(x.permute(0, 2, 1), self.Tweight).permute(0, 2, 1)

        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean

        return x_period, y


class TimeSeg(nn.Module):
    def __init__(self, input_len, pred_len, window_size, stride, hidden_dim, window_type, device):
        super().__init__()
        self.input_len = input_len
        self.pred_len = pred_len
        self.window_size = window_size
        self.stride = stride
        self.seg_num = (input_len - window_size) // stride + 1

        windows = [
            self._build_full_window(i, input_len, window_size, stride, window_type, device)
            for i in range(self.seg_num)
        ]
        self.register_buffer("windows", torch.stack(windows, dim=0), persistent=False)

        self.time_linear = nn.Sequential(
            nn.Linear(self.input_len, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.pred_len),
        )

    @staticmethod
    def _build_full_window(index, input_len, window_size, stride, window_type, device):
        start = index * stride
        end = start + window_size

        if window_type == "gaussian":
            grid = torch.linspace(-3, 3, window_size, device=device)
            window = torch.exp(-(grid ** 2) / (2 * 0.4 ** 2))
            window = window / window.max()
        else:
            window = torch.ones(window_size, device=device)

        full_window = torch.zeros(input_len, device=device)
        full_window[start:end] = window
        return full_window

    def forward(self, x, Tweight):
        # x: [B, C, L], windows: [S, L]
        segx = x.unsqueeze(2) * self.windows.to(x.device).view(1, 1, self.seg_num, self.input_len)
        segw = torch.fft.rfft(segx, dim=-1)

        freq_weight = torch.softmax(Tweight, dim=0)
        segw = torch.sum(segw * freq_weight.view(1, 1, self.seg_num, -1), dim=2)

        y = torch.fft.irfft(segw, n=self.input_len, dim=-1)
        return self.time_linear(y)
