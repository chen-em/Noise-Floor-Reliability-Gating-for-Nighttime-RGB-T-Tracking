"""Noise-Floor-Aware Reliability Gate (NFRG) -- closed-form, parameter-free.

The gate estimates, for every frame, how trustworthy each modality is and
returns two reliabilities u = (u_vis, u_tir) in [0, 1].  The values directly
scale the cross-modal attention guidance in every fusion block:

  * r2dte (thermal attention guided by visible) is scaled by u_vis
  * dte2r (visible attention guided by thermal) is scaled by u_tir

so that an unreliable modality is progressively excluded from the
cross-modal interaction instead of corrupting the reliable one.

Visible reliability
-------------------
Two physically meaningful factors are multiplied:

  1. Noise-floor term.  The additive white-noise level of the visible
     luminance map L is estimated with Immerkaer's (1996) fast robust
     estimator

         sigma_hat = sqrt(pi/2) / (6 * H * W) * sum |L (*) M|,
         M = [[1,-2,1],[-2,4,-2],[1,-2,1]],

     and the low-frequency structure energy is S = std(avgpool_8x8(L)).
     The Wiener-style ratio  S^2 / (S^2 + (kappa * sigma_hat)^2)  is ~1 for
     structured, (almost) noise-free frames and tends to 0 when additive
     noise dominates the structure (sigma >= 1 in normalised units).
     kappa = 4 gives a safety margin so that the very low sensor noise of
     genuinely dark but clean frames is not penalised.

  2. Exposure term.  L is expressed in ImageNet-normalised units, where
     black is -2.0 and the full range is 4.44.  d = (mean(L) + 2) / 4.44 is
     the mean brightness fraction and d / (d + 0.02) softly down-weights
     frames that are essentially black (extreme low light).

Thermal reliability
-------------------
Thermal imagery is not affected by the low-light noise studied here; its
dominant failure mode is target/background thermal crossover.  We therefore
use the target-vs-background contrast proxy c = |mean(centre) - mean(ring)|
on the thermal luminance map (the tracker centres the target) and set
u_tir = c / (c + 0.02).

The gate has **no learnable parameters**, so it cannot over-fit the training
noise statistics and behaves identically under distribution shift.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet normalisation constants of the input pipeline
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_BLACK = sum(-m / s for m, s in zip(_MEAN, _STD)) / 3.0      # ~ -1.99
_RANGE = sum(1.0 / s for s in _STD) / 3.0                    # ~ +4.43 (black -> white)

_KAPPA = 4.0        # noise-floor safety margin
_DARK0 = 0.02       # half-saturation of the exposure term
_CONTRAST0 = 0.02   # half-saturation of the thermal contrast term
_EPS = 1e-6

_NOISE_KERNEL = torch.tensor([[1.0, -2.0, 1.0],
                              [-2.0, 4.0, -2.0],
                              [1.0, -2.0, 1.0]])


def noise_floor_estimate(lum):
    """Immerkaer fast noise standard-deviation estimate.

    lum: (B, 1, H, W) luminance map -> (B,) estimated noise std.
    """
    b, _, h, w = lum.shape
    k = _NOISE_KERNEL.to(device=lum.device, dtype=lum.dtype).view(1, 1, 3, 3)
    resp = F.conv2d(lum, k, padding=1)
    return resp.abs().mean(dim=(1, 2, 3)) * math.sqrt(math.pi / 2.0) / 6.0


def structure_energy(lum, pool=8):
    """Low-frequency structure energy: std of pooled luminance."""
    pooled = F.avg_pool2d(lum, kernel_size=pool, stride=pool)
    return pooled.std(dim=(1, 2, 3), unbiased=False)


def thermal_contrast(lum, focus=0.5):
    """Target-vs-background contrast on the (centred) thermal crop."""
    b, _, h, w = lum.shape
    ch, cw = int(h * focus), int(w * focus)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    centre = lum[:, :, y0:y0 + ch, x0:x0 + cw].mean(dim=(1, 2, 3))
    mask = torch.ones_like(lum, dtype=torch.bool)
    mask[:, :, y0:y0 + ch, x0:x0 + cw] = False
    ring = lum[mask].view(b, -1).mean(dim=1)
    return (centre - ring).abs()


class ReliabilityGate(nn.Module):
    """Parameter-free reliability gate.  Returns (B, 2) reliabilities."""

    def __init__(self, kappa=_KAPPA, dark0=_DARK0, contrast0=_CONTRAST0):
        super().__init__()
        self.kappa = kappa
        self.dark0 = dark0
        self.contrast0 = contrast0

    @torch.no_grad()
    def forward(self, x):
        x = x.float()
        lum_v = x[:, :3].mean(dim=1, keepdim=True)
        lum_t = x[:, 3:].mean(dim=1, keepdim=True)

        sigma = noise_floor_estimate(lum_v)
        s = structure_energy(lum_v)
        u_snr = s * s / (s * s + (self.kappa * sigma) ** 2 + _EPS)

        d = ((lum_v.mean(dim=(1, 2, 3)) - _BLACK) / _RANGE).clamp(0.0, 1.0)
        u_exp = d / (d + self.dark0)

        u_vis = u_snr * u_exp

        c = thermal_contrast(lum_t)
        u_tir = c / (c + self.contrast0)
        return torch.stack([u_vis, u_tir], dim=-1)