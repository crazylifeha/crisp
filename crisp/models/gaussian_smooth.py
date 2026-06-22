"""Gaussian sliding window smoothing for segmentation logits.

Vendored here so `crisp_segmentor.py` can be imported without relying on other repos.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


def gaussian_kernel_2d(sigma: float, kernel_size: Optional[int] = None) -> Tensor:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if kernel_size is None:
        kernel_size = int(math.ceil(6 * sigma)) | 1
    if kernel_size % 2 == 0:
        kernel_size += 1

    half = kernel_size // 2
    x = torch.arange(-half, half + 1, dtype=torch.float32)
    g1d = torch.exp(-0.5 * (x / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g2d = g1d.unsqueeze(0) * g1d.unsqueeze(1)
    return g2d.unsqueeze(0).unsqueeze(0)


def gaussian_smooth_logits(logits: Tensor, sigma: float, kernel_size: Optional[int] = None) -> Tensor:
    if sigma <= 0:
        return F.softmax(logits.float(), dim=1) if logits.dim() == 4 else F.softmax(logits.float(), dim=0)

    probs = F.softmax(logits.float(), dim=1) if logits.dim() == 4 else F.softmax(logits.float(), dim=0)
    if probs.dim() == 3:
        probs = probs.unsqueeze(0)

    kernel = gaussian_kernel_2d(sigma, kernel_size).to(device=logits.device, dtype=probs.dtype)
    c = probs.shape[1]
    kernel = kernel.expand(c, 1, -1, -1)
    pad = kernel.shape[2] // 2

    smoothed = F.conv2d(probs, kernel, padding=pad, groups=c)
    smoothed = smoothed / (smoothed.sum(dim=1, keepdim=True) + 1e-8)
    if logits.dim() == 3:
        smoothed = smoothed.squeeze(0)
    return smoothed

