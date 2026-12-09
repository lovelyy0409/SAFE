import random
from typing import Optional, Tuple, Dict, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class SFMAnchoredRRF(nn.Module):
    """Frequency-domain filter using Spectral Flatness Measure (SFM) as dynamic anchor.
    
    This filter computes a dynamic threshold based on SFM, which serves as a physical
    anchor to prevent feature collapse. Higher SFM (more noise) leads to higher
    threshold, filtering more frequency components.
    
    The threshold is computed as: dynamic_threshold = sigmoid(SFM_Scale * SFM + SFM_Bias),
    where SFM_Scale and SFM_Bias are learnable parameters.
    """
    
    def __init__(self, n_freqs: int, num_features: int = 1, init_alpha: float = 10.0, use_sfm_anchor: bool = True):
        """Initialize SFMAnchoredRRF.
        
        Args:
            n_freqs: Number of frequency bins (unused, kept for compatibility).
            num_features: Number of features/channels.
            init_alpha: Initial value for sigmoid sharpness parameter.
            use_sfm_anchor: If True, use SFM as physical anchor. If False, use purely learnable threshold.
        """
        super().__init__()
        self.use_sfm_anchor = use_sfm_anchor
        self.sfm_scale = nn.Parameter(torch.ones(1, num_features, 1))
        self.sfm_bias = nn.Parameter(torch.zeros(1, num_features, 1))
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.softplus = nn.Softplus()
        
        # For ablation: purely learnable threshold (when use_sfm_anchor=False)
        if not self.use_sfm_anchor:
            self.learnable_threshold = nn.Parameter(torch.zeros(1, num_features, 1))

    def _compute_sfm(self, amplitudes: torch.Tensor) -> torch.Tensor:
        """Compute Spectral Flatness Measure (SFM).
        
        SFM = Geometric Mean / Arithmetic Mean of power spectrum.
        Higher SFM indicates flatter spectrum (more noise-like).
        Lower SFM indicates peaky spectrum (more signal-like).
        
        Args:
            amplitudes: Frequency magnitude tensor [batch, features, freqs].
        
        Returns:
            SFM scores [batch, features, 1] in range [0, 1].
        """
        power_spec = amplitudes.pow(2) + 1e-8
        geo_mean = torch.exp(torch.mean(torch.log(power_spec), dim=-1, keepdim=True))
        ari_mean = torch.mean(power_spec, dim=-1, keepdim=True)
        return geo_mean / (ari_mean + 1e-8)

    def forward(
        self, 
        fft_magnitude: torch.Tensor, 
        norm_amp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate frequency mask based on SFM-anchored dynamic threshold.
        
        Args:
            fft_magnitude: FFT magnitude [batch, features, freqs] (for SFM computation).
            norm_amp: Normalized amplitude [batch, features, freqs] in [0, 1] (for mask comparison).
        
        Returns:
            Tuple of (mask, dynamic_threshold, sfm_score):
                - mask: Soft frequency mask [batch, features, freqs] in [0, 1]
                - dynamic_threshold: Threshold values [batch, features, 1] in [0, 1]
                - sfm_score: SFM scores [batch, features, 1] in [0, 1] (or None if not using SFM)
        """
        # Compute SFM score as physical anchor
        sfm_score = self._compute_sfm(fft_magnitude)
        

        
        return sfm_score


class NoiseScorer(nn.Module):
    """Compute noise scores via frequency-domain reconstruction error.
    
    Uses SFM-anchored RRF filter to separate signal from noise in frequency domain,
    then computes reconstruction error as noise score. The entire computation is
    differentiable, allowing gradients from task loss to flow back to RRF parameters.
    """
    
    def __init__(
        self, 
        seq_len: int, 
        num_features: int = 1, 
        init_alpha: float = 10.0, 
        detrend_method: str = 'robust_ols',
        use_instance_norm: bool = True,
        use_sfm_anchor: bool = True
    ):
        """Initialize NoiseScorer.
        
        Args:
            seq_len: Sequence length.
            num_features: Number of features/channels.
            init_alpha: Initial value for RRF sigmoid sharpness parameter.
            detrend_method: Detrending method. Options:
                - 'none': No detrending
                - 'simple': Simple end-to-end linear detrending
                - 'robust_ols': Robust OLS detrending (Ours)
            use_instance_norm: Whether to apply instance-level normalization to FFT amplitudes.
            use_sfm_anchor: Whether to use SFM as physical anchor in RRF filter.
        """
        super().__init__()
        self.n_freqs = seq_len // 2 + 1
        self.detrend_method = detrend_method
        self.use_instance_norm = use_instance_norm
        self.rrf_filter = SFMAnchoredRRF(
            self.n_freqs, 
            num_features=num_features, 
            init_alpha=init_alpha,
            use_sfm_anchor=use_sfm_anchor
        )
        
        # # Prepare detrending buffers for robust_ols method
        # if self.detrend_method == 'robust_ols':
        #     time_steps = torch.arange(seq_len).float()
        #     X = torch.stack([torch.ones(seq_len), time_steps], dim=1)
        #     self.register_buffer('pinv_X', torch.linalg.pinv(X))
        #     self.register_buffer('time_steps', time_steps)
        # elif self.detrend_method == 'simple':
        #     # For simple detrending, we only need seq_len and time steps
        #     self.register_buffer('seq_len_tensor', torch.tensor(seq_len))
        #     self.register_buffer('time_steps', torch.arange(seq_len).float())
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        return_details: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute noise scores from input time series.
        
        Args:
            inputs: Input tensor of shape [batch, seq_len, features] or [batch, features, seq_len].
            return_details: If True, return detailed information including intermediate results.
        
        Returns:
            If return_details=False: noise_scores tensor [batch_size]
            If return_details=True: dict with keys:
                - 'noise_scores': [batch_size]
                - 'original': [batch, features, seq_len]
                - 'reconstructed': [batch, features, seq_len]
                - 'mask': [batch, features, freqs]
                - 'fft_magnitude_log1p': [batch, features, freqs]
                - 'norm_amp': [batch, features, freqs]
                - 'threshold': [batch, features, 1] (in log1p space)
                - 'sfm_score': [batch, features, 1]
                - 'dynamic_threshold': [batch, features, 1] (in normalized space)
        """
        # Handle input format: [B, T, C] -> [B, C, T]


        if inputs.dim() == 3 and inputs.shape[1] != inputs.shape[2]:
            inputs_permuted = inputs.transpose(1, 2)
        else:
            inputs_permuted = inputs
        
        batch_size, num_features, seq_len = inputs_permuted.shape
        
        # --- 1. Detrending (Ablation Study) ---
        trend = None
        process_input = inputs_permuted
        
        # if self.detrend_method == 'robust_ols':
        #     # Ours: Robust OLS detrending to prevent spectral leakage
        #     # Reshape to [B*C, L] for batch matrix multiplication
        #     flat_input = inputs_permuted.reshape(-1, seq_len)
            
        #     # Solve Y = X*beta => beta = Y @ pinv(X)^T
        #     # flat_input: [N, L], pinv_X: [2, L] -> coeffs: [N, 2]
        #     coeffs = flat_input @ self.pinv_X.t()
            
        #     # Calculate Trend: y = intercept + slope * t
        #     # intercept: coeffs[:, 0], slope: coeffs[:, 1]
        #     slope = coeffs[:, 1].unsqueeze(1)      # [N, 1]
        #     intercept = coeffs[:, 0].unsqueeze(1)  # [N, 1]
            
        #     # [N, 1] * [1, L] + [N, 1] -> [N, L]
        #     trend_flat = slope * self.time_steps.unsqueeze(0) + intercept
        #     trend = trend_flat.reshape(batch_size, num_features, seq_len)
            
        #     # Detrend for FFT
        #     process_input = inputs_permuted - trend
        
        # elif self.detrend_method == 'simple':
        #     # Ablation: Simple end-to-end detrending (connect first and last points)
        #     start_val = inputs_permuted[:, :, 0:1]  # [B, C, 1]
        #     end_val = inputs_permuted[:, :, -1:]    # [B, C, 1]
            
        #     # Linear slope from start to end
        #     slope = (end_val - start_val) / (seq_len - 1)  # [B, C, 1]
            
        #     # Build trend line: start + slope * t
        #     # time_steps: [L], slope: [B, C, 1] -> trend: [B, C, L]
        #     trend = start_val + slope * self.time_steps.view(1, 1, -1)
            
        #     # Detrend for FFT
        #     process_input = inputs_permuted - trend
        
        # # elif self.detrend_method == 'none': No detrending, use original input

        # --- 2. FFT and Filter ---
        fft_result = torch.fft.rfft(process_input, dim=-1)
        fft_magnitude = torch.abs(fft_result)
        fft_log = torch.log1p(fft_magnitude)
        
        # --- 3. Instance Normalization (Ablation Study) ---
        if self.use_instance_norm:
            # Ours: Instance-level normalization to [0, 1] for handling amplitude heterogeneity
            amp_min = torch.amin(fft_log, dim=-1, keepdim=True)
            amp_max = torch.amax(fft_log, dim=-1, keepdim=True)
            amp_range = torch.clamp(amp_max - amp_min, min=1e-6)
            norm_amp = (fft_log - amp_min) / amp_range  # [batch, features, freqs] in [0, 1]
        else:
            # Ablation: No normalization, use raw log1p magnitude
            norm_amp = fft_log
            amp_min = torch.zeros_like(fft_log[:, :, 0:1])
            amp_range = torch.ones_like(fft_log[:, :, 0:1])
        
        # Apply SFM-anchored RRF filter
        # mask, dynamic_threshold, sfm_score = self.rrf_filter(fft_log, norm_amp)
        sfm_score = self.rrf_filter(fft_log, norm_amp)
        
        # # Reconstruct signal using filtered frequencies
        # filtered_fft = fft_result * mask
        # reconstructed_residual = torch.fft.irfft(filtered_fft, n=seq_len, dim=-1)
        
        # # Add trend back (if detrended) to compare with original input
        # if self.detrend_method in ['robust_ols', 'simple'] and trend is not None:
        #     reconstructed = reconstructed_residual + trend
        # else:
        #     reconstructed = reconstructed_residual
        
        # # Compute noise score as reconstruction error (MAE)
        # noise_scores = (inputs_permuted - reconstructed).abs().mean(dim=(1, 2))
        
        # if return_details:
        #     # Convert threshold from normalized space to original log1p magnitude space
        #     threshold_log1p = dynamic_threshold * amp_range + amp_min  # [batch, features, 1]
            
        #     return {
        #         'noise_scores': noise_scores,
        #         'original': inputs_permuted,
        #         'reconstructed': reconstructed,
        #         'mask': mask,
        #         'fft_magnitude_log1p': fft_log,
        #         'norm_amp': norm_amp,
        #         'threshold': threshold_log1p,
        #         'sfm_score': sfm_score,
        #         'dynamic_threshold': dynamic_threshold
        #     }
        
        return sfm_score