"""
Quality-driven routing for multimodal MoE (innovation point 2).

The reliability scalar u (shared with the RQG quality gate) is injected into
the HMoE combining logits through a tiny learnable router. This makes expert
selection conditioned on modality quality: under low-light / noisy visible
input the model can rely more on the thermal-specialised experts.

Design constraints:
  - The router's last layer is zero-initialised, so loading the official
    SEATrack checkpoint yields exactly the original behaviour.
  - Only a few hundred new parameters are introduced; the frozen backbone
    is untouched.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_modality_quality(x):
    """Compute per-modality reliability from a normalised 6-channel tensor.

    Args:
        x: (B, 6, H, W) normalised images (RGB channels first, IR last).
    Returns:
        u: (B, 2) reliability in [0, 1] for (visible, thermal).
    """
    b = x.shape[0]
    vis = x[:, :3].reshape(b, 3, -1)
    ir = x[:, 3:].reshape(b, 3, -1)

    # contrast: standard deviation of normalised pixels
    c_vis = vis.std(dim=-1).mean(dim=-1)
    c_ir = ir.std(dim=-1).mean(dim=-1)
    # luminance proxy: after ImageNet normalisation, dark input has negative mean
    l_vis = vis.mean(dim=(-1, -2))

    u_vis = torch.sigmoid(1.5 * (c_vis - 0.6)) * torch.sigmoid(1.0 * (l_vis + 0.5))
    u_ir = torch.sigmoid(1.5 * (c_ir - 0.6))
    return torch.stack([u_vis, u_ir], dim=-1)


class QualityRouter(nn.Module):
    """Maps the 2-d quality vector to an additive expert bias."""

    def __init__(self, num_experts, hidden=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_experts),
        )
        # zero-initialise the last layer -> identical to the original model
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, u):
        return self.net(u)
