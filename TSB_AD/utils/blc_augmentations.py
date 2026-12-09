import random
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


DEFAULT_AUGMENTATIONS = (
    "spike",
    "speedup",
    "noise",
    "cutoff",
    "average",
    "wander",
    "contextual",
)


class BLCMultiAugmenter:
    """
    Time-series augmentation for batched windows in [B, L, C] format.

    For each augmentation type and each sample in the batch, this module randomly
    selects one or more channels and one temporal region. Unselected channels are
    kept unchanged. The output is a list of augmented [B, L, C] tensors.
    """

    def __init__(
        self,
        augmentations: Sequence[str] = DEFAULT_AUGMENTATIONS,
        min_channels: int = 1,
        max_channels: Optional[int] = None,
        min_range: int = 1,
        max_range: Optional[int] = None,
        spike_scale: float = 3.0,
        noise_scale: float = 0.1,
        cutoff_use_global_channel_range: bool = True,
        average_kernel_ratio: float = 0.2,
        average_kernel_min: int = 3,
        wander_scale: float = 1.0,
        contextual_scale_std: float = 0.5,
        contextual_shift_scale: float = 1.0,
        speedup_factors: Sequence[float] = (0.5, 2.0),
        seed: Optional[int] = None,
    ):
        self.augmentations = tuple(a.lower() for a in augmentations)
        self.min_channels = min_channels
        self.max_channels = max_channels
        self.min_range = min_range
        self.max_range = max_range
        self.spike_scale = spike_scale
        self.noise_scale = noise_scale
        self.cutoff_use_global_channel_range = cutoff_use_global_channel_range
        self.average_kernel_ratio = average_kernel_ratio
        self.average_kernel_min = average_kernel_min
        self.wander_scale = wander_scale
        self.contextual_scale_std = contextual_scale_std
        self.contextual_shift_scale = contextual_shift_scale
        self.speedup_factors = tuple(float(f) for f in speedup_factors)
        self._rng = random.Random(seed)

        unknown = set(self.augmentations) - set(DEFAULT_AUGMENTATIONS)
        if unknown:
            raise ValueError(f"Unknown augmentation type(s): {sorted(unknown)}")

    def __call__(self, x: torch.Tensor, return_names: bool = False):
        return self.augment(x, return_names=return_names)

    def augment(self, x: torch.Tensor, return_names: bool = False):
        self._validate_x(x)
        augmented = []
        for aug_name in self.augmentations:
            augmented.append(self._apply_one(x, aug_name))
        if return_names:
            return augmented, list(self.augmentations)
        return augmented

    def _validate_x(self, x: torch.Tensor):
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x)}")
        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, L, C], got {tuple(x.shape)}")
        if x.shape[1] < 1 or x.shape[2] < 1:
            raise ValueError(f"x has invalid temporal/channel shape: {tuple(x.shape)}")

    def _apply_one(self, x: torch.Tensor, aug_name: str) -> torch.Tensor:
        out = x.clone()
        bsz, _, _ = x.shape
        for b in range(bsz):
            channels = self._sample_channels(x.shape[2])
            start, end = self._sample_range(x.shape[1])
            for c in channels:
                if aug_name == "spike":
                    self._spike(out, b, c)
                elif aug_name == "speedup":
                    self._speedup(out, b, c, start, end)
                elif aug_name == "noise":
                    self._noise(out, b, c, start, end)
                elif aug_name == "cutoff":
                    self._cutoff(out, b, c, start, end)
                elif aug_name == "average":
                    self._average(out, b, c, start, end)
                elif aug_name == "wander":
                    self._wander(out, b, c, start, end)
                elif aug_name == "contextual":
                    self._contextual(out, b, c, start, end)
        return out

    def _sample_channels(self, n_channels: int) -> List[int]:
        max_channels = n_channels if self.max_channels is None else min(self.max_channels, n_channels)
        min_channels = min(max(self.min_channels, 1), max_channels)
        n_selected = self._rng.randint(min_channels, max_channels)
        return self._rng.sample(range(n_channels), n_selected)

    def _sample_range(self, length: int) -> Tuple[int, int]:
        min_range = min(max(self.min_range, 1), length)
        max_range = length if self.max_range is None else min(max(self.max_range, min_range), length)
        seg_len = self._rng.randint(min_range, max_range)
        start = self._rng.randint(0, length - seg_len)
        return start, start + seg_len

    def _channel_std(self, out: torch.Tensor, b: int, c: int) -> torch.Tensor:
        std = out[b, :, c].detach().std(unbiased=False)
        return torch.clamp(std, min=1e-6)

    def _spike(self, out: torch.Tensor, b: int, c: int):
        length = out.shape[1]
        loc = self._rng.randint(0, length - 1)
        scale = self._channel_std(out, b, c) * self.spike_scale
        out[b, loc, c] = out[b, loc, c] + torch.randn((), device=out.device, dtype=out.dtype) * scale

    def _noise(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        scale = self._channel_std(out, b, c) * self.noise_scale
        noise = torch.randn((end - start,), device=out.device, dtype=out.dtype) * scale
        out[b, start:end, c] = out[b, start:end, c] + noise

    def _cutoff(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        source = out[b, :, c] if self.cutoff_use_global_channel_range else out[b, start:end, c]
        low = torch.min(source)
        high = torch.max(source)
        value = low + torch.rand((), device=out.device, dtype=out.dtype) * (high - low)
        out[b, start:end, c] = value

    def _average(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        segment = out[b, start:end, c]
        seg_len = segment.numel()
        if seg_len <= 1:
            return
        kernel = max(self.average_kernel_min, int(round(seg_len * self.average_kernel_ratio)))
        kernel = min(kernel, seg_len)
        if kernel % 2 == 0:
            kernel = max(1, kernel - 1)
        pad = kernel // 2
        y = segment.view(1, 1, -1)
        y = F.pad(y, (pad, pad), mode="replicate")
        y = F.avg_pool1d(y, kernel_size=kernel, stride=1)
        out[b, start:end, c] = y.view(-1)[:seg_len]

    def _speedup(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        segment = out[b, start:end, c]
        seg_len = segment.numel()
        if seg_len <= 2:
            return
        factor = self._rng.choice(self.speedup_factors)
        warped_len = max(2, int(round(seg_len / factor)))
        y = segment.view(1, 1, -1)
        warped = F.interpolate(y, size=warped_len, mode="linear", align_corners=False)
        restored = F.interpolate(warped, size=seg_len, mode="linear", align_corners=False)
        out[b, start:end, c] = restored.view(-1)

    def _wander(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        seg_len = end - start
        if seg_len <= 0:
            return
        baseline = (
            torch.randn((), device=out.device, dtype=out.dtype)
            * self._channel_std(out, b, c)
            * self.wander_scale
        )
        drift = torch.linspace(0, 1, steps=seg_len, device=out.device, dtype=out.dtype) * baseline
        out[b, start:end, c] = out[b, start:end, c] + drift
        if end < out.shape[1]:
            out[b, end:, c] = out[b, end:, c] + baseline

    def _contextual(self, out: torch.Tensor, b: int, c: int, start: int, end: int):
        channel_std = self._channel_std(out, b, c)
        scale = 1.0 + torch.randn((), device=out.device, dtype=out.dtype) * self.contextual_scale_std
        shift = torch.randn((), device=out.device, dtype=out.dtype) * channel_std * self.contextual_shift_scale
        out[b, start:end, c] = out[b, start:end, c] * scale + shift


def augment_blc_batch(
    x: torch.Tensor,
    augmentations: Sequence[str] = DEFAULT_AUGMENTATIONS,
    min_channels: int = 1,
    max_channels: Optional[int] = None,
    min_range: int = 1,
    max_range: Optional[int] = None,
    seed: Optional[int] = None,
    return_names: bool = False,
    **kwargs,
):
    """
    One-shot interface for augmenting a [B, L, C] tensor.

    Returns:
        list[torch.Tensor]: each tensor has shape [B, L, C].
        If return_names=True, returns (augmented_list, augmentation_names).
    """
    augmenter = BLCMultiAugmenter(
        augmentations=augmentations,
        min_channels=min_channels,
        max_channels=max_channels,
        min_range=min_range,
        max_range=max_range,
        seed=seed,
        **kwargs,
    )
    return augmenter.augment(x, return_names=return_names)


__all__ = ["BLCMultiAugmenter", "augment_blc_batch", "DEFAULT_AUGMENTATIONS"]
