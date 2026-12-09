import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchinfo
import tqdm
from torch import optim
from torch.utils.data import DataLoader

from ..utils.dataset import ReconstructDataset
from ..utils.torch_utility import EarlyStoppingTorch, adjust_learning_rate, get_gpu


class Normalize(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False, subtract_last=False, non_norm=False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            return self._normalize(x)
        if mode == "denorm":
            return self._denormalize(x)
        raise NotImplementedError

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)


class DataEmbeddingWoPos(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        del x_mark
        return self.dropout(self.value_embedding(x))


class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return residual, moving_mean


class DFTSeriesDecomp(nn.Module):
    def __init__(self, top_k: int = 5):
        super().__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x, dim=1)
        freq = torch.abs(xf)
        freq[:, 0, :] = 0
        k = min(self.top_k, freq.shape[1])
        top_k_freq, _ = torch.topk(freq, k=k, dim=1)
        threshold = top_k_freq[:, -1:, :]
        xf = torch.where(freq >= threshold, xf, torch.zeros_like(xf))
        x_season = torch.fft.irfft(xf, n=x.size(1), dim=1)
        x_trend = x - x_season
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.down_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    ),
                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list):
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.up_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                    nn.GELU(),
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ]
        )

    def forward(self, trend_list):
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.channel_independence = configs.channel_independence

        if configs.decomp_method == "moving_avg":
            self.decomposition = SeriesDecomp(configs.moving_avg)
        elif configs.decomp_method == "dft_decomp":
            self.decomposition = DFTSeriesDecomp(configs.top_k)
        else:
            raise ValueError("decomp_method must be moving_avg or dft_decomp")

        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(configs.d_model, configs.d_ff),
                nn.GELU(),
                nn.Linear(configs.d_ff, configs.d_model),
            )

        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.GELU(),
            nn.Linear(configs.d_ff, configs.d_model),
        )

    def forward(self, x_list):
        length_list = [x.size(1) for x in x_list]

        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decomposition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.enc_in = configs.enc_in
        self.layer = configs.e_layers

        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(configs) for _ in range(configs.e_layers)])

        if self.channel_independence:
            self.enc_embedding = DataEmbeddingWoPos(1, configs.d_model, configs.dropout)
            self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
        else:
            self.enc_embedding = DataEmbeddingWoPos(configs.enc_in, configs.d_model, configs.dropout)
            self.projection_layer = nn.Linear(configs.d_model, configs.c_out, bias=True)

        self.normalize_layers = nn.ModuleList(
            [
                Normalize(
                    configs.enc_in,
                    affine=True,
                    non_norm=True if configs.use_norm == 0 else False,
                )
                for _ in range(configs.down_sampling_layers + 1)
            ]
        )

    def _multi_scale_process_inputs(self, x_enc):
        if self.configs.down_sampling_layers <= 0:
            return [x_enc]

        if self.configs.down_sampling_method == "max":
            down_pool = nn.MaxPool1d(self.configs.down_sampling_window, return_indices=False)
        elif self.configs.down_sampling_method == "avg":
            down_pool = nn.AvgPool1d(self.configs.down_sampling_window)
        else:
            raise ValueError("Only max and avg down_sampling_method are supported in this wrapper")

        x_enc_ori = x_enc.permute(0, 2, 1)
        x_enc_sampling_list = [x_enc]

        for _ in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

        return x_enc_sampling_list

    def anomaly_detection(self, x_enc):
        batch_size, _, n_vars = x_enc.size()
        x_enc_list = self._multi_scale_process_inputs(x_enc)

        x_list = []
        for i, x in enumerate(x_enc_list):
            bsz, length, channels = x.size()
            x = self.normalize_layers[i](x, "norm")
            if self.channel_independence:
                x = x.permute(0, 2, 1).contiguous().reshape(bsz * channels, length, 1)
            x_list.append(x)

        enc_out_list = [self.enc_embedding(x, None) for x in x_list]

        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)
        dec_out = self.projection_layer(enc_out_list[0])
        if self.channel_independence:
            dec_out = dec_out.reshape(batch_size, n_vars, self.seq_len).permute(0, 2, 1).contiguous()

        dec_out = self.normalize_layers[0](dec_out, "denorm")
        #return dec_out,enc_out_list[0]
        return dec_out

    def forward(self, x_enc):
        return self.anomaly_detection(x_enc)


class TimeMixer:
    def __init__(
        self,
        win_size=100,
        enc_in=1,
        epochs=30,
        batch_size=32,
        lr=1e-4,
        patience=3,
        features="M",
        lradj="type1",
        dim=32,
        d_ff=512,
        e_layers=2,
        dropout=0.1,
        moving_avg=25,
        top_k=5,
        decomp_method="moving_avg",
        down_sampling_method="avg",
        down_sampling_window=2,
        down_sampling_layers=2,
        channel_independence=False,
        use_norm=1,
        validation_size=0.2,
    ):
        super().__init__()
        self.win_size = win_size
        self.enc_in = enc_in
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.epochs = epochs
        self.features = features
        self.lradj = lradj
        self.validation_size = validation_size
        self.__anomaly_score = None
        self.y_hats = None

        self.device = get_gpu(True)

        down_sampling_layers = self._valid_down_sampling_layers(
            win_size, down_sampling_window, down_sampling_layers
        )
        configs = SimpleNamespace(
            seq_len=win_size,
            pred_len=0,
            label_len=0,
            enc_in=enc_in,
            c_out=enc_in,
            d_model=dim,
            d_ff=d_ff,
            e_layers=e_layers,
            dropout=dropout,
            moving_avg=moving_avg,
            top_k=top_k,
            decomp_method=decomp_method,
            down_sampling_method=down_sampling_method,
            down_sampling_window=down_sampling_window,
            down_sampling_layers=down_sampling_layers,
            channel_independence=channel_independence,
            use_norm=use_norm,
        )

        self.model = Model(configs).float().to(self.device)
        self.model_optim = optim.Adam(self.model.parameters(), lr=self.lr)
        self.criterion = nn.MSELoss()
        self.anomaly_criterion = nn.MSELoss(reduction="none")
        self.early_stopping = EarlyStoppingTorch(None, patience=self.patience)
        self.input_shape = (self.batch_size, self.win_size, self.enc_in)

    @staticmethod
    def _valid_down_sampling_layers(win_size, down_sampling_window, requested_layers):
        layers = 0
        current_len = win_size
        for _ in range(requested_layers):
            if current_len % down_sampling_window != 0:
                break
            next_len = current_len // down_sampling_window
            if next_len < 2:
                break
            layers += 1
            current_len = next_len
        return layers

    def _make_loader(self, data, shuffle):
        return DataLoader(
            dataset=ReconstructDataset(data, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=shuffle,
        )

    def fit(self, data):
        ts_train = data[: int((1 - self.validation_size) * len(data))]
        ts_valid = data[int((1 - self.validation_size) * len(data)) :]

        train_loader = self._make_loader(ts_train, shuffle=True)
        valid_loader = self._make_loader(ts_valid, shuffle=False) if len(ts_valid) >= self.win_size else None

        for epoch in range(1, self.epochs + 1):
            train_loss = 0.0
            self.model.train()

            loop = tqdm.tqdm(enumerate(train_loader), total=len(train_loader), leave=True)
            for i, (batch_x, _) in loop:
                self.model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_x)
                loss.backward()
                self.model_optim.step()

                train_loss += loss.detach().cpu().item()
                loop.set_description(f"Training Epoch [{epoch}/{self.epochs}]")
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss / (i + 1))

            if valid_loader is not None and len(valid_loader) > 0:
                self.model.eval()
                total_loss = []
                loop = tqdm.tqdm(enumerate(valid_loader), total=len(valid_loader), leave=True)
                with torch.no_grad():
                    for _, (batch_x, _) in loop:
                        batch_x = batch_x.float().to(self.device)
                        outputs = self.model(batch_x)
                        loss = self.criterion(outputs, batch_x)
                        total_loss.append(loss.detach().cpu().item())
                        loop.set_description(f"Valid Epoch [{epoch}/{self.epochs}]")

                valid_loss = float(np.average(total_loss))
                loop.set_postfix(valid_loss=valid_loss)
                self.early_stopping(valid_loss, self.model)
            else:
                avg_train_loss = train_loss / max(len(train_loader), 1)
                self.early_stopping(avg_train_loss, self.model)

            if self.early_stopping.early_stop:
                print("   Early stopping<<<")
                break

            adjust_learning_rate(self.model_optim, epoch + 1, self.lradj, self.lr)

    def decision_function(self, data):
        test_loader = self._make_loader(data, shuffle=False)

        self.model.eval()
        scores = []
        y_hats = []

        loop = tqdm.tqdm(enumerate(test_loader), total=len(test_loader), leave=True)
        with torch.no_grad():
            for _, (batch_x, _) in loop:
                batch_x = batch_x.float().to(self.device)
                outputs = self.model(batch_x)
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)

                scores.append(score.detach().cpu().numpy()[:, -1])
                y_hats.append(outputs.detach().cpu().numpy()[:, -1])
                loop.set_description("Testing Phase: ")

        scores = np.concatenate(scores, axis=0).reshape(-1)
        self.__anomaly_score = scores
        self.y_hats = np.concatenate(y_hats, axis=0)

        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array(
                [self.__anomaly_score[0]] * math.ceil((self.win_size - 1) / 2)
                + list(self.__anomaly_score)
                + [self.__anomaly_score[-1]] * ((self.win_size - 1) // 2)
            )

        return self.__anomaly_score

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score

    def get_y_hat(self) -> np.ndarray:
        return self.y_hats

    def param_statistic(self, save_file):
        model_stats = torchinfo.summary(self.model, self.input_shape, verbose=0)
        with open(save_file, "w") as f:
            f.write(str(model_stats))


