import math
import torchinfo
import torch
import numpy as np
import torch.nn.functional as F

from torch import nn
from einops import rearrange, reduce, repeat

import os


import math
import scipy
import torch
import torch.nn.functional as F

from torch import nn, einsum
from functools import partial
from einops import rearrange, reduce
from scipy.fftpack import next_fast_len
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import numpy as np

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

def identity(t, *args, **kwargs):
    return t

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv1d(dim, default(dim_out, dim), 3, padding=1)
    )

def Downsample(dim, dim_out=None):
    return nn.Conv1d(dim, default(dim_out, dim), 4, 2, 1)


# normalization functions

def normalize_to_neg_one_to_one(x):
    return x * 2 - 1

def unnormalize_to_zero_to_one(x):
    return (x + 1) * 0.5

# Conditional embedding
class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, d_model, hidden_size):
        super().__init__()
        self.embedding_table = nn.Linear(d_model, hidden_size , bias=True)

    def forward(self, y):
        embeddings=self.embedding_table(y)
        return embeddings



# sinusoidal positional embeds

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        #print(emb.shape,x.shape)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# learnable positional embeds

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Each position gets its own embedding
        # Since indices are always 0 ... max_len, we don't have to do a look-up
        self.pe = nn.Parameter(torch.empty(1, max_len, d_model))  # requires_grad automatically set to True
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [batch size, sequence length, embed dim]
            output: [batch size, sequence length, embed dim]
        """
        # print(x.shape)
        x = x + self.pe
        return self.dropout(x)


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1-math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class series_decomp_multi(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp_multi, self).__init__()
        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]
        self.layer = torch.nn.Linear(1, len(kernel_size))

    def forward(self, x):
        moving_mean=[]
        for func in self.moving_avg:
            moving_avg = func(x)
            moving_mean.append(moving_avg.unsqueeze(-1))
        moving_mean=torch.cat(moving_mean,dim=-1)
        moving_mean = torch.sum(moving_mean*nn.Softmax(-1)(self.layer(x.unsqueeze(-1))),dim=-1)
        res = x - moving_mean
        return res, moving_mean 


class Transpose(nn.Module):
    """ Wrapper class of torch.transpose() for Sequential module. """
    def __init__(self, shape: tuple):
        super(Transpose, self).__init__()
        self.shape = shape

    def forward(self, x):
        return x.transpose(*self.shape)
    

class Conv_MLP(nn.Module):
    def __init__(self, in_dim, out_dim, resid_pdrop=0.):
        super().__init__()
        self.sequential = nn.Sequential(
            Transpose(shape=(1, 2)),
            # nn.Conv1d(in_dim, out_dim, 3, stride=1, padding=1),
            nn.Conv1d(in_dim, out_dim, kernel_size=3, stride=1, padding=1),  ## hucfg925
            # nn.Conv1d(in_dim, out_dim, kernel_size=5, stride=1, padding=2),
            nn.Dropout(p=resid_pdrop),
        )

    def forward(self, x):
        return self.sequential(x).transpose(1, 2)
    

class Transformer_MLP(nn.Module):
    def __init__(self, n_embd, mlp_hidden_times, act, resid_pdrop):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Conv1d(in_channels=n_embd, out_channels=int(mlp_hidden_times * n_embd), kernel_size=1, padding=0),
            act,
            nn.Conv1d(in_channels=int(mlp_hidden_times * n_embd), out_channels=int(mlp_hidden_times * n_embd), kernel_size=3, padding=1),
            act,
            nn.Conv1d(in_channels=int(mlp_hidden_times * n_embd), out_channels=n_embd,  kernel_size=3, padding=1),
            nn.Dropout(p=resid_pdrop),
        )

    def forward(self, x):
        return self.sequential(x)
    

class GELU2(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * F.sigmoid(1.702 * x)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class AdaLayerNorm(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.emb = SinusoidalPosEmb(n_embd)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(n_embd, n_embd*2)
        self.layernorm = nn.LayerNorm(n_embd, elementwise_affine=False)
        # self.condemb = LabelEmbedder(d_model,n_embd)
        # self.layernorm = nn.LayerNorm(n_embd)

    def forward(self, x, timestep, label_emb=None):

        emb = self.emb(timestep)
        # print(emb.shape)
        # exit()
        if label_emb is not None:
            # print(emb.shape)
            # print(label_emb.shape)
            emb = emb + label_emb

        #print(emb.shape)

        emb = self.linear(self.silu(emb)).unsqueeze(1)

        #emb = self.linear(self.silu(emb))

        #print(emb.shape)


        #print(torch.chunk(emb, 2, dim=2).shape)
        #exit()

        scale, shift = torch.chunk(emb, 2, dim=2)
        x = self.layernorm(x) * (1 + scale) + shift
        return x
    



## hunote: our backbone network is most same as diffusion-TS. Diffusion-TS backbone has really good potential!!
class TrendBlock(nn.Module):
    """
    Model trend of time series using the polynomial regressor.
    """
    def __init__(self, in_dim, out_dim, in_feat, out_feat, act):
        super(TrendBlock, self).__init__()
        trend_poly = 3
        self.trend = nn.Sequential(
            nn.Conv1d(in_channels=in_dim, out_channels=trend_poly, kernel_size=3, padding=1),
            act,
            Transpose(shape=(1, 2)),
            nn.Conv1d(in_feat, out_feat, 3, stride=1, padding=1)
        )

        lin_space = torch.arange(1, out_dim + 1, 1) / (out_dim + 1)
        self.poly_space = torch.stack([lin_space ** float(p + 1) for p in range(trend_poly)], dim=0)

    def forward(self, input):
        b, c, h = input.shape
        x = self.trend(input).transpose(1, 2)
        trend_vals = torch.matmul(x.transpose(1, 2), self.poly_space.to(x.device))
        trend_vals = trend_vals.transpose(1, 2)
        return trend_vals
    

class MovingBlock(nn.Module):
    """
    Model trend of time series using the moving average.
    """
    def __init__(self, out_dim):
        super(MovingBlock, self).__init__()
        size = max(min(int(out_dim / 4), 24), 4)
        self.decomp = series_decomp(size)

    def forward(self, input):
        b, c, h = input.shape
        x, trend_vals = self.decomp(input)
        return x, trend_vals


class FourierLayer(nn.Module):
    """
    Model seasonality of time series using the inverse DFT.
    """
    def __init__(self, d_model, low_freq=1, factor=1):
        super().__init__()
        self.d_model = d_model
        self.factor = factor
        self.low_freq = low_freq

    def forward(self, x):
        """x: (b, t, d)"""
        if x is None:
            raise ValueError("Input x is None!")   
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Input x is not a tensor, got {type(x)}")
    
        b, t, d = x.shape



        x_freq = torch.fft.rfft(x, dim=1)


        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq:-1]
            f = torch.fft.rfftfreq(t)[self.low_freq:-1]
        else:
            x_freq = x_freq[:, self.low_freq:]
            f = torch.fft.rfftfreq(t)[self.low_freq:]

        x_freq, index_tuple = self.topk_freq(x_freq)
        f = repeat(f, 'f -> b f d', b=x_freq.size(0), d=x_freq.size(2)).to(x_freq.device)
        f = rearrange(f[index_tuple], 'b f d -> b f () d').to(x_freq.device)
        return self.extrapolate(x_freq, f, t)

    def extrapolate(self, x_freq, f, t):
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)
        t = rearrange(torch.arange(t, dtype=torch.float),
                      't -> () () t ()').to(x_freq.device)

        amp = rearrange(x_freq.abs(), 'b f d -> b f () d')
        phase = rearrange(x_freq.angle(), 'b f d -> b f () d')
        x_time = amp * torch.cos(2 * math.pi * f * t + phase)
        return reduce(x_time, 'b f t d -> b t d', 'sum')

    def topk_freq(self, x_freq):
        length = x_freq.shape[1]
        top_k = int(self.factor * math.log(length))
        values, indices = torch.topk(x_freq.abs(), top_k, dim=1, largest=True, sorted=True)
        mesh_a, mesh_b = torch.meshgrid(torch.arange(x_freq.size(0)), torch.arange(x_freq.size(2)), indexing='ij')
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        return x_freq, index_tuple
    

class SeasonBlock(nn.Module):
    """
    Model seasonality of time series using the Fourier series.
    """
    def __init__(self, in_dim, out_dim, factor=1):
        super(SeasonBlock, self).__init__()
        season_poly = factor * min(32, int(out_dim // 2))
        self.season = nn.Conv1d(in_channels=in_dim, out_channels=season_poly, kernel_size=1, padding=0)
        fourier_space = torch.arange(0, out_dim, 1) / out_dim
        p1, p2 = (season_poly // 2, season_poly // 2) if season_poly % 2 == 0 \
            else (season_poly // 2, season_poly // 2 + 1)
        s1 = torch.stack([torch.cos(2 * np.pi * p * fourier_space) for p in range(1, p1 + 1)], dim=0)
        s2 = torch.stack([torch.sin(2 * np.pi * p * fourier_space) for p in range(1, p2 + 1)], dim=0)
        self.poly_space = torch.cat([s1, s2])

    def forward(self, input):
        b, c, h = input.shape
        x = self.season(input)
        season_vals = torch.matmul(x.transpose(1, 2), self.poly_space.to(x.device))
        season_vals = season_vals.transpose(1, 2)
        return season_vals


### precompute_freqs_cis/reshape_for_broadcast/apply_rotary_emb are rope code adapted from LLama code
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis
def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)
def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class FullAttention(nn.Module):
    def __init__(self,
                 n_embd, # the embed dim
                 n_head, # the number of heads
                 attn_pdrop=0.1, # attention dropout prob
                 resid_pdrop=0.1, # residual attention dropout prob
                 max_len = None
                 
    ):
        super().__init__()
        assert n_embd % n_head == 0

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)

        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

        self.q_norm = RMSNorm(n_embd)
        self.k_norm = RMSNorm(n_embd)

        self.freqs_cis = precompute_freqs_cis(
            n_embd // n_head,
            max_len * 4,  ## if we use register, the overall length can be longer.
            50000,  ## 
        )

     
        self.regi_num = 128
        self.register = nn.Parameter(torch.randn([1, self.regi_num, n_embd]))


    def forward(self, x, mask=None):
        # x = torch.cat([self.register.repeat(x.shape[0],1,1), x], 1)
        #print("issccss")

        B, T, C = x.size()
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)


        k = self.k_norm(k) + 0.1*k
        q = self.q_norm(q) + 0.1*q

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)


        if int(os.environ.get('hucfg_attention_rope_use', '-1')) == 1: 
            freqs_cis = self.freqs_cis.cuda()[0 : T]
            q, k = apply_rotary_emb(q.permute(0,2,1,3), k.permute(0,2,1,3), freqs_cis=freqs_cis)
            q, k = q.permute(0,2,1,3), k.permute(0,2,1,3)



        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))) # (B, nh, T, T)

        att = F.softmax(att, dim=-1) # (B, nh, T, T)
        # att = torch.sigmoid(att)
        att = self.attn_drop(att)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side, (B, T, C)
        att = att.mean(dim=1, keepdim=False) # (B, T, T)

        # output projection
        y = self.resid_drop(self.proj(y))
        # y = y[:,self.regi_num:,:]

        return y, att


class CrossAttention(nn.Module):
    def __init__(self,
                 n_embd, # the embed dim
                 condition_embd, # condition dim
                 n_head, # the number of heads
                 attn_pdrop=0.1, # attention dropout prob
                 resid_pdrop=0.1, # residual attention dropout prob
                 max_len = None
    ):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(condition_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(condition_embd, n_embd)
        
        # regularization
        self.attn_drop = nn.Dropout(attn_pdrop)
        self.resid_drop = nn.Dropout(resid_pdrop)
        # output projection
        self.proj = nn.Linear(n_embd, n_embd)
        self.n_head = n_head

        self.q_norm = RMSNorm(n_embd)
        self.k_norm = RMSNorm(n_embd)

        self.freqs_cis = precompute_freqs_cis(
            n_embd // n_head,
            max_len * 4,
            50000,  ## hucfg913
        )
     

        self.regi_num = 128
        self.register = nn.Parameter(torch.randn([1, self.regi_num, n_embd]))
        self.register_2 = nn.Parameter(torch.randn([1, self.regi_num, n_embd]))


    def forward(self, x, encoder_output, mask=None):
        
        # x = torch.cat([self.register.repeat(x.shape[0],1,1), x], 1)

        # encoder_output = torch.cat([self.register_2.repeat(x.shape[0],1,1), encoder_output], 1)

        
        B, T, C = x.size()
        B, T_E, _ = encoder_output.size()
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(encoder_output)
        q = self.query(x)



        k = self.k_norm(k) + 0.1*k  ## residual qk norm
        q = self.q_norm(q) + 0.1*q

        k = k.view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        freqs_cis = self.freqs_cis.cuda()[0 : T]
        q, k = apply_rotary_emb(q.permute(0,2,1,3), k.permute(0,2,1,3), freqs_cis=freqs_cis)
        q, k = q.permute(0,2,1,3), k.permute(0,2,1,3)

        

        v = self.value(encoder_output).view(B, T_E, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))) # (B, nh, T, T)

        att = F.softmax(att, dim=-1) # (B, nh, T, T)
        # att = torch.sigmoid(att)  ## sigmoid attention infact 

        att = self.attn_drop(att)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side, (B, T, C)
        att = att.mean(dim=1, keepdim=False) # (B, T, T)


        y = self.resid_drop(self.proj(y))
        # y = y[:,self.regi_num:,:]

        return y, att
        

class EncoderBlock(nn.Module):
    """ an unassuming Transformer block """
    def __init__(self,
                 n_embd=1024,
                 n_head=16,
                 attn_pdrop=0.1,
                 resid_pdrop=0.1,
                 mlp_hidden_times=4,
                 activate='GELU',
                 max_len = None
                 ):
        super().__init__()

        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = FullAttention(
                n_embd=n_embd,
                n_head=n_head,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                max_len = max_len
            )
        
        assert activate in ['GELU', 'GELU2']
        act = nn.GELU() if activate == 'GELU' else GELU2()

        self.mlp = nn.Sequential(
                nn.Linear(n_embd, mlp_hidden_times * n_embd),
                act,
                nn.Linear(mlp_hidden_times * n_embd, n_embd),
                nn.Dropout(resid_pdrop),
            )
        
    def forward(self, x, timestep, mask=None, label_emb=None):
        a, att = self.attn(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))   # only one really use encoder_output
        return x, att


class Encoder(nn.Module):
    def __init__(
        self,
        n_layer=14,
        n_embd=1024,
        n_head=16,
        attn_pdrop=0.,
        resid_pdrop=0.,
        mlp_hidden_times=4,
        block_activate='GELU',
        max_len = None
    ):
        super().__init__()

        self.blocks = nn.Sequential(*[EncoderBlock(
                n_embd=n_embd,
                n_head=n_head,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                mlp_hidden_times=mlp_hidden_times,
                activate=block_activate,
                max_len = max_len
        ) for _ in range(n_layer)])

    def forward(self, input, t, padding_masks=None, label_emb=None):
        x = input
        #print("55651651651561")
        #print(t.shape)
        #print(x.shape)
        # print(label_emb is None)
        for block_idx in range(len(self.blocks)):  
            x, _ = self.blocks[block_idx](x, t, mask=padding_masks, label_emb=label_emb)

        return x


class DecoderBlock(nn.Module):
    """ an unassuming Transformer block """
    def __init__(self,
                 n_channel,
                 n_feat,
                 n_embd=1024,
                 n_head=16,
                 attn_pdrop=0.1,
                 resid_pdrop=0.1,
                 mlp_hidden_times=4,
                 activate='GELU',
                 condition_dim=1024,
                 max_len = None
                 ):
        super().__init__()
        
        self.ln1 = AdaLayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        # self.ln2 = AdaLayerNorm(n_embd)

        self.attn1 = FullAttention(
                n_embd=n_embd,
                n_head=n_head,
                attn_pdrop=attn_pdrop, 
                resid_pdrop=resid_pdrop,
                max_len = max_len
                )
        self.attn2 = CrossAttention(
                n_embd=n_embd,
                condition_embd=condition_dim,
                n_head=n_head,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                max_len = max_len
                )
        
        self.ln1_1 = AdaLayerNorm(n_embd)
        # self.ln1_1 = nn.LayerNorm(n_embd)

        assert activate in ['GELU', 'GELU2']
        act = nn.GELU() if activate == 'GELU' else GELU2()

        self.trend = TrendBlock(n_channel, n_channel, n_embd, n_feat, act=act)
        self.seasonal = FourierLayer(d_model=n_embd)


        self.mlp = nn.Sequential(
            nn.Linear(n_embd, mlp_hidden_times * n_embd),
            act,
            nn.Linear(mlp_hidden_times * n_embd, n_embd),
            nn.Dropout(resid_pdrop),
        )

        self.proj = nn.Conv1d(n_channel, n_channel * 2, 1)
        self.linear = nn.Linear(n_embd, n_feat)

    def forward(self, x, encoder_output, timestep, mask=None, label_emb=None):
        a, att = self.attn1(self.ln1(x, timestep, label_emb), mask=mask)
        x = x + a

        a, att = self.attn2(self.ln1_1(x, timestep), encoder_output, mask=mask)
        x = x + a
        x1, x2 = self.proj(x).chunk(2, dim=1)
        trend, season = self.trend(x1), self.seasonal(x2)
        x = x + self.mlp(self.ln2(x))


        m = torch.mean(x, dim=1, keepdim=True)
        return x - m, self.linear(m), trend, season
    

class Decoder(nn.Module):
    def __init__(
        self,
        n_channel,
        n_feat,
        n_embd=1024,
        n_head=16,
        n_layer=10,
        attn_pdrop=0.1,
        resid_pdrop=0.1,
        mlp_hidden_times=4,
        block_activate='GELU',
        condition_dim=512,
        max_len = None
    ):
      super().__init__()
      self.d_model = n_embd
      self.n_feat = n_feat
      self.blocks = nn.Sequential(*[DecoderBlock(
                n_feat=n_feat,
                n_channel=n_channel,
                n_embd=n_embd,
                n_head=n_head,
                attn_pdrop=attn_pdrop,
                resid_pdrop=resid_pdrop,
                mlp_hidden_times=mlp_hidden_times,
                activate=block_activate,
                condition_dim=condition_dim,
                max_len = max_len
        ) for _ in range(n_layer)])
      
    def forward(self, x, t, enc, padding_masks=None, label_emb=None):
        b, c, _ = x.shape
        # att_weights = []
        mean = []
        season = torch.zeros((b, c, self.d_model), device=x.device)
        trend = torch.zeros((b, c, self.n_feat), device=x.device)
        for block_idx in range(len(self.blocks)):
            x, residual_mean, residual_trend, residual_season = \
                self.blocks[block_idx](x, enc, t, mask=padding_masks, label_emb=label_emb)
            season += residual_season
            trend += residual_trend
            mean.append(residual_mean)

        mean = torch.cat(mean, dim=1)
        return x, mean, trend, season


class Transformer(nn.Module):
    def __init__(
        self,
        n_feat,
        n_channel,
        n_layer_enc=3,
        n_layer_dec=3,
        n_embd=256,
        n_heads=8,
        attn_pdrop=0.1,
        resid_pdrop=0.1,
        mlp_hidden_times=4,
        block_activate='GELU',
        max_len=2048,
        conv_params=None,
        **kwargs
    ):
        super().__init__()
        self.emb = Conv_MLP(n_feat, n_embd, resid_pdrop=resid_pdrop)
        self.inverse = Conv_MLP(n_embd, n_feat, resid_pdrop=resid_pdrop)

        if conv_params is None or conv_params[0] is None:
            if n_feat < 32 and n_channel < 64:
                kernel_size, padding = 1, 0
            else:
                kernel_size, padding = 5, 2
        else:
            kernel_size, padding = conv_params

        self.combine_s = nn.Conv1d(n_embd, n_feat, kernel_size=kernel_size, stride=1, padding=padding,
                                   padding_mode='circular', bias=False)
        self.combine_m = nn.Conv1d(n_layer_dec, 1, kernel_size=1, stride=1, padding=0,
                                   padding_mode='circular', bias=False)
        self.max_len = max_len
        self.encoder = Encoder(n_layer_enc, n_embd, n_heads, attn_pdrop, resid_pdrop, mlp_hidden_times, block_activate, max_len = self.max_len)

        self.decoder = Decoder(n_channel, n_feat, n_embd, n_heads, n_layer_dec, attn_pdrop, resid_pdrop, mlp_hidden_times,
                               block_activate, condition_dim=n_embd, max_len = self.max_len)

    def forward(self, input, t, padding_masks=None, return_res=False,label_emb=None):
        emb = self.emb(input)


        inp_enc = emb
        # print(label_emb.shape)
        enc_cond = self.encoder(inp_enc, t, padding_masks=padding_masks,label_emb=label_emb)
        #print("dashjfkjhdsafklafdjskdlafkl")
        inp_dec = emb
        output, mean, trend, season = self.decoder(inp_dec, t, enc_cond, padding_masks=padding_masks,label_emb=label_emb)

        res = self.inverse(output)
        res_m = torch.mean(res, dim=1, keepdim=True)
        season_error = self.combine_s(season.transpose(1, 2)).transpose(1, 2) + res - res_m
        trend = self.combine_m(mean) + res_m + trend
        out = trend+season_error

  

        return out

import math
import torch
import torch.nn.functional as F
from torch import nn
from einops import reduce
import tqdm
from torch.utils.data import DataLoader
import os
from ..utils.dataset import ReconstructDataset
from torch import nn, optim
from ..utils.torch_utility import EarlyStoppingTorch, get_gpu
from .FFTDecomposition import FFTDecomposition
from .FFTDecomposition import DecompositionVisualizer
from .multiscale_fusion import Pyramid1D
from .multiscale_fusion import Pyramid
from .multiscale_fusion import AntiAlias1D
from .TimesNet import TimesNet
from ..utils.blc_augmentations import augment_blc_batch
from ..utils.freq import fft_analysis_and_save
from ..utils.score import build_patch_score_map
from ..utils.fft import fft_topk_decompose
from .MLP import MLP
from .MLP import WrapperModel
from .AnomalyTransformer import AnomalyTransformer
from .Freq import Freq
from .OmniAnomaly import OmniAnomaly
from .FITS import FITS
from .Donut import Donut
from .TimeMixer import TimeMixer
from .LearnableFFT import LearnableTopKFFT
class FMTS(nn.Module):
    
    def __init__(
            self,
            feature_size,
            seq_length=100,
            n_layer_enc=3,
            n_layer_dec=6,
            d_model=None,
            n_heads=4,
            mlp_hidden_times=4,
            attn_pd=0.,
            resid_pd=0.,
            kernel_size=None,
            padding_size=None,
            batchsize = 128,
            validation_size=0.2,
            win_size=100,
            epochs=3,
            lr=1e-3,
            n_emb=256,
            dim=32,
            timesteps=4,
            scaler=1000,
            **kwargs
    ):
        super().__init__()


        self.seq_length = win_size
        self.feature_size = feature_size
        self.batch_size = batchsize
        self.validation_size = validation_size
        self.win_size = win_size
        self.epochs = 3
        self.lr=lr
        self.criterion = nn.MSELoss()
        self.n_emb = n_emb
        self.dim = dim
        self.timesteps = timesteps
        self.scaler = scaler
        
#        cuda = True
#        self.cuda = cuda


        self.device = get_gpu(True)

        print(self.device)


        #self.model = Transformer(n_feat=feature_size, n_channel=seq_length).to(self.device)
        self.model = MLP(self.scaler, self.dim,feature_size, self.seq_length).to(self.device)

        
        self.decomp = FFTDecomposition(top_k=3, trend_kernel=25)
        self.vis = DecompositionVisualizer(save_dir="vis_results")

        #plug-and-play models list
        #self.model1 = TimesNet(win_size=self.win_size,enc_in=self.feature_size,lr=self.lr,batch_size=self.batch_size,dim=self.dim)
        self.model1 = AnomalyTransformer(win_size=win_size, input_c=self.feature_size, lr=lr, batch_size=self.batch_size,dim=self.dim)
        #self.model1 = OmniAnomaly(win_size=self.win_size, feats=self.feature_size, lr=self.lr)
        #self.model1 = FITS(win_size=self.win_size, input_c=self.feature_size, lr=self.lr, batch_size=self.batch_size)
        #self.model1 = Donut(win_size=self.win_size, input_c=self.feature_size, lr=self.lr, batch_size=self.batch_size,latent_dim=self.dim)
        #self.model1 = TimeMixer(win_size=self.win_size, enc_in=self.feature_size, lr=self.lr, batch_size=self.batch_size,dim=self.dim)
        #self.model1 = WrapperModel(dim=self.dim,feature_size=self.feature_size, seq_len=self.win_size).to(self.device)
        self.norm = nn.LayerNorm(self.win_size, elementwise_affine=False, eps=1e-6)
        self.aa_fine = AntiAlias1D(self.feature_size, kernel_size=5)
        self.alpha = 3  ## t shifting, change to 1 is the uniform sampling during inference
        self.time_scalar = 1000 ## scale 0-1 to 0-1000 for time embedding

        self.num_timesteps = int(os.environ.get('hucfg_num_steps', '4'))
        self.cond = LabelEmbedder(self.dim*self.win_size,self.n_emb)
        #self.cond = nn.Linear(self.dim*12,self.win_size).to(self.device)

        self.patch_size = 20
        self.stride = 20
        self.seg_size = 10
        self.seg_stride = 10
        self.win_type = 'gaussian'
        self.freq = Freq(self.seq_length,self.seq_length,self.feature_size,self.seg_size,self.seg_stride,self.device,self.win_type).to(self.device)
        self.learnable_fft = LearnableTopKFFT(seq_len=self.seq_length,feature_size=self.feature_size,top_k=3,exclude_dc=False).to(self.device)
        self.model_optim = optim.Adam(list(self.model.parameters())+list(self.cond.parameters())+ list(self.model1.model.parameters())+list(self.freq.parameters())+ list(self.learnable_fft.parameters()), lr=self.lr)
    
   
    def output(self, x, t, padding_masks=None,label_emb=None):
        output = self.model(x, t, label_emb)
        return output



    @torch.no_grad()
    def sample(self, shape,x_start,cond=None):
        
        
        self.eval()

        zt = torch.randn(shape).cuda()  ## init the noise

        ## t shifting from stable diffusion 3
        timesteps = torch.linspace(0, 1, self.num_timesteps+1)
        t_shifted = 1-(self.alpha * timesteps) / (1 + (self.alpha - 1) * timesteps)
        t_shifted = t_shifted.flip(0)

        for t_curr, t_prev in zip(t_shifted[:-1], t_shifted[1:]):
            step = t_prev - t_curr
            v = self.output(zt.clone(), torch.tensor([t_curr*self.time_scalar]).unsqueeze(0).repeat(zt.shape[0], 1).cuda().squeeze(), padding_masks=None,label_emb=cond)                  
            zt = zt.clone() + step * v 

        return zt
    def generate_mts(self, x_start,batch_size=32,cond=None):
        feature_size, seq_length = self.feature_size, self.seq_length
        return self.sample((batch_size, seq_length, feature_size),x_start,cond)


    def _train_loss(self, x_start ,cond=None):
        
        z0 = torch.randn_like(x_start)
        z1 = x_start
        t = torch.rand(z0.shape[0], 1, 1).to(z0.device)
        if str(os.environ.get('hucfg_t_sampling', 'uniform')) == 'logitnorm':
            t = torch.sigmoid(torch.randn(z0.shape[0], 1, 1)).to(z0.device)

        z_t =  t * z1 + (1.-t) * z0


        target = z1 - z0
        model_out = self.output(z_t, t.squeeze()*self.time_scalar,padding_masks=None,label_emb=cond)
        train_loss = F.mse_loss(model_out, target, reduction='none')



        
        train_loss = reduce(train_loss, 'b ... -> b (...)', 'mean')
        train_loss = train_loss.mean()
        return train_loss.mean()

    def forward(self, x):
        
        b, c, n, device, feature_size, = *x.shape, x.device, self.feature_size
        assert n == feature_size, f'number of variable must be {feature_size}'
        return self._train_loss(x_start=x)



    def fast_sample_infill(self, shape, target, partial_mask=None,cond=None):

        z0 = torch.randn(shape).cuda()
        z1 = zt = z0

        for t in range(self.num_timesteps):
            t = t/self.num_timesteps  ## scale to 0-1
            z0 = torch.randn(shape).cuda()  ## re init the z0
            target_t = target*t + z0*(1-t)  ## get the noisy target
            zt = z1*t + z0*(1-t)  ##
            zt[partial_mask] = target_t[partial_mask]  ## replace with the noisy version of given ground truth information
            v = self.output(zt, torch.tensor([t*self.time_scalar]).cuda(), None,label_emb=cond) 
            z1 = zt.clone() + (1 - t) * v  ## one step euler
        return z1


    def fit(self, data):
        tsTrain = data[:int((1-self.validation_size)*len(data))]
        tsValid = data[int((1-self.validation_size)*len(data)):]
        print(tsTrain.shape)

        train_loader = DataLoader(
            dataset=ReconstructDataset(tsTrain, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=True,num_workers=4,drop_last=True
        )
        
        valid_loader = DataLoader(
            dataset=ReconstructDataset(tsValid, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=False
        )
        
        train_steps = len(train_loader)
        print(train_steps)
        for epoch in range(1, self.epochs + 1):
            ## Training
            train_loss = 0
            rec_loss = 0
            self.model.train()
            
            loop = tqdm.tqdm(enumerate(train_loader),total=len(train_loader),leave=True)
            for i, (batch_x, _) in loop:
                self.model_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                self.aa_fine = self.aa_fine.to(self.device)
                self.cond = self.cond.to(self.device)
                x_topk, x_residual = self.learnable_fft(batch_x)

                low_freq = x_topk
                high_freq = x_residual

                B = batch_x.shape[0]
                start_index = i * self.batch_size + torch.arange(B, device=self.device)
                cycle_index = start_index.long() % self.freq.cycle_len
                x,y = self.freq(batch_x,cycle_index)

                low_freq = x_topk
                high_freq = y
                # high_freq = y+batch_x

                low_freq = low_freq.permute(0,2,1)
                low_freq = self.aa_fine(low_freq)
                low_freq = low_freq.permute(0,2,1)
                rec,_ = self.model1.model(low_freq)
                rec_loss = self.criterion(rec,low_freq)

                #获取条件
                _,encoder = self.model1.model(low_freq)
                
                #MLP的条件嵌入
                cond = encoder.detach()
                lab_emb = cond

                res_x = high_freq


                # print(res_x.shape)
                loss = self._train_loss(res_x,cond=lab_emb)
                loss = loss+rec_loss
                
                loss.backward()
                self.model_optim.step()
                
                train_loss += loss.cpu().item()
                
                loop.set_description(f'Training Epoch [{epoch}/{self.epochs}]')
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss/(i+1))
            print(rec_loss,loss)

                        
    def decision_function(self, data):
        test_loader = DataLoader(
            dataset=ReconstructDataset(data, window_size=self.win_size),
            batch_size=self.batch_size,
            shuffle=False,num_workers=4
        )
        
        self.model.eval()
        attens_energy = []
        attens_energy_low = []
        attens_energy_high = []
        y_hats = []
        y_hats1 = []
        x_datas = []
        res_datas = []
        choice = []
        self.anomaly_criterion = nn.MSELoss(reduce=False)
        
        loop = tqdm.tqdm(enumerate(test_loader),total=len(test_loader),leave=True)
        with torch.no_grad():
            for i, (batch_x, _) in loop:
                batch_x = batch_x.float().to(self.device)
                self.aa_fine = self.aa_fine.to(self.device)
                x_topk, x_residual = self.learnable_fft(batch_x)
                low_freq = x_topk
                high_freq = x_residual

                B = batch_x.shape[0]
                start_index = i * self.batch_size + torch.arange(B, device=self.device)
                cycle_index = start_index.long() % self.freq.cycle_len
                x,y = self.freq(batch_x,cycle_index)

                low_freq = x_topk
                high_freq = y

                recon,encoder = self.model1.model(low_freq)
                
                #MLP的条件嵌入
                cond = encoder.detach()
                lab_emb = cond
                res_x = high_freq


                res_x_bcl = res_x.permute(0,2,1)
                res_x_patch = res_x_bcl.unfold(dimension=-1, size=self.patch_size, step=self.stride)

                resscore_bcl,resscore_bcn = build_patch_score_map(res_x_patch)
                resscore_blc = resscore_bcl.permute(0,2,1)
                blc_mean = resscore_blc.mean(1)
                mean_expand = blc_mean.unsqueeze(dim=1)  # shape [B, 1, C]
                mask = resscore_blc > mean_expand*0.6



                outputs_flow = self.fast_sample_infill(res_x.shape,res_x,partial_mask=mask,cond=lab_emb)

                outputs = outputs_flow
                score_recon = torch.mean(self.anomaly_criterion(low_freq, recon), dim=-1)
                score_flow = torch.mean(self.anomaly_criterion(high_freq, outputs), dim=-1)
                score = score_recon + score_flow 

                
                x = torch.squeeze(batch_x, -1)
                res = torch.squeeze(res_x,-1)
                y_hat = torch.squeeze(low_freq, -1)
                y_hat1 = torch.squeeze(recon, -1)
                chosen = torch.squeeze(outputs_flow, -1)


                score = score.detach().cpu().numpy()[:, -1]
                score_low = score_recon.detach().cpu().numpy()[:, -1]
                score_high = score_flow.detach().cpu().numpy()[:, -1]

                y_hat = y_hat.detach().cpu().numpy()[:, -1]
                y_hat1 = y_hat1.detach().cpu().numpy()[:, -1]
                x_data = x.detach().cpu().numpy()[:, -1]
                res_data = res.detach().cpu().numpy()[:, -1]
                choose = chosen.detach().cpu().numpy()[:, -1]


                
                attens_energy.append(score)
                attens_energy_low.append(score_low)
                attens_energy_high.append(score_high)
                y_hats.append(y_hat)
                y_hats1.append(y_hat1)
                x_datas.append(x_data)
                res_datas.append(res_data)
                choice.append(choose)
                loop.set_description(f'Testing Phase: ')

        attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
        attens_energy_low = np.concatenate(attens_energy_low, axis=0).reshape(-1)
        attens_energy_high = np.concatenate(attens_energy_high, axis=0).reshape(-1)
        print(attens_energy.shape)

        print(attens_energy_low.shape,"low")
        print(attens_energy_high.shape,"high")

        scores = np.array(attens_energy)
        scores_low = np.array(attens_energy_low)
        scores_high = np.array(attens_energy_high)

 
        assert scores.ndim == 1
        assert scores_low.ndim == 1
        assert scores_high.ndim == 1
        
        import shutil
        self.save_path = None
        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)
            
        self.__anomaly_score = scores
        self.y_hats = y_hats

        


        if self.__anomaly_score.shape[0] < len(data):
            self.__anomaly_score = np.array([self.__anomaly_score[0]]*math.ceil((self.win_size-1)/2) + 
                        list(self.__anomaly_score) + [self.__anomaly_score[-1]]*((self.win_size-1)//2))

        if scores_low.shape[0] < len(data):
            scores_low = np.array([scores_low[0]]*math.ceil((self.win_size-1)/2) + 
                        list(scores_low) + [scores_low[-1]]*((self.win_size-1)//2))


        if score_high[0] < len(data):
            scores_high = np.array([scores_high[0]]*math.ceil((self.win_size-1)/2) + 
                        list(scores_high) + [scores_high[-1]]*((self.win_size-1)//2))
        low = scores_low
        high = scores_high
        
        return self.__anomaly_score,low,high
    def param_statistic(self):
        pass






