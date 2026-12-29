from __future__ import annotations
import torch


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    nonlinear = ((srgb.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4)
    return torch.where(srgb <= 0.04045, srgb / 12.92, nonlinear)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    nonlinear = 1.055 * linear.clamp_min(0.0031308).pow(1.0 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, 12.92 * linear, nonlinear)
