"""
Innovation 1: Noise-Decoupled Alignment (NDA) -- residual degradation adapter.

A tiny residual head estimates a degradation-related component from the
normalised low-light (RGB) feature tokens, and only the signal component
(feature - noise) is used for cross-modal alignment. The head is
zero-initialised so warm-starting from the official SEATrack checkpoint
reproduces the original behaviour exactly, and it is trained end-to-end by
the tracking objective only.

The optional self-supervised regulariser (`decoupling_loss`) is kept for
reproducibility of the ablation in the paper; the final recipe sets
MODEL.NOISE_LOSS_WEIGHT = 0 and does not use it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoiseDecoupling(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        hid = max(dim // reduction, 16)
        self.head = nn.Sequential(
            nn.Linear(dim, hid, bias=False),
            nn.GELU(),
            nn.Linear(hid, dim, bias=False),
        )
        # zero-init last layer -> noise = 0 at warm start
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, x):
        """x: (B, N, C) normalised low-light tokens -> (signal, noise)."""
        noise = self.head(x)
        signal = x - noise
        return signal, noise


def decoupling_loss(noise_list, signal_list, sparse_weight=1.0, decor_weight=0.1):
    """Lightweight self-supervised regularisation.

    noise_list / signal_list: lists of (B, N, C) tensors collected per layer.
    """
    if not noise_list:
        return torch.tensor(0.0), {}
    n = torch.stack([nt.mean(dim=1) for nt in noise_list], dim=0)  # (L, B, C)
    s = torch.stack([st.mean(dim=1) for st in signal_list], dim=0)
    sparse = n.abs().mean()
    # cosine decorrelation between token-averaged noise and signal statistics
    n_c = n - n.mean(dim=-1, keepdim=True)
    s_c = s - s.mean(dim=-1, keepdim=True)
    cos = F.cosine_similarity(n_c, s_c, dim=-1).abs().mean()
    loss = sparse_weight * sparse + decor_weight * cos
    return loss, {'Loss/noise_sparse': sparse.item(), 'Loss/noise_decorr': cos.item()}
