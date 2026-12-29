"""
Reliability Quality Gate (RQG) for low-light RGB-T tracking.

This module is intentionally *training-free*: it estimates the reliability of
each modality from statistics of the current crop and produces fusion weights.
It can therefore be plugged into a frozen SEATrack checkpoint without any
re-training (compatible with the "reuse official weights" constraint).

Visible branch : reliability is dominated by low illumination and sensor noise.
                 We use a signal-to-noise-like ratio (mean intensity / Laplacian
                 noise) plus global contrast.
Thermal branch : reliability is dominated by target-background thermal contrast.
                 We use intensity contrast plus Sobel gradient energy.
"""
import cv2
import numpy as np


class ReliabilityQualityGate:
    def __init__(self, tau_rgb=3.0, tau_tir=0.12, grad_tau=0.06,
                 temperature=0.10, floor=0.35):
        self.tau_rgb = tau_rgb
        self.tau_tir = tau_tir
        self.grad_tau = grad_tau
        import os
        self.temperature = float(os.environ.get('RQG_TEMP', temperature))
        self.floor = float(os.environ.get('RQG_FLOOR', floor))

    @staticmethod
    def _gray(img):
        arr = np.asarray(img)
        if arr.ndim == 2:
            return arr.astype(np.float32)
        if arr.shape[-1] == 1:
            return arr[..., 0].astype(np.float32)
        # images arrive as RGB (see get_x_frame), thermal is replicated gray
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    def rgb_quality(self, rgb):
        g = self._gray(rgb)
        mean_lum = float(g.mean())
        noise = float(np.sqrt(cv2.Laplacian(g, cv2.CV_32F).var()))
        snr = mean_lum / (noise + 1e-6)
        q_lum = 1.0 - np.exp(-snr / self.tau_rgb)
        q_con = 1.0 - np.exp(-(float(g.std()) / 255.0) / 0.05)
        return float(np.clip(0.6 * q_lum + 0.4 * q_con, 0.0, 1.0))

    def tir_quality(self, tir):
        g = self._gray(tir)
        q_con = 1.0 - np.exp(-(float(g.std()) / 255.0) / self.tau_tir)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        grad = float(np.sqrt(gx * gx + gy * gy).mean()) / 255.0
        q_grad = 1.0 - np.exp(-grad / self.grad_tau)
        return float(np.clip(0.5 * q_con + 0.5 * q_grad, 0.0, 1.0))

    def __call__(self, image, focus=0.5):
        """image: (H, W, 6) uint8, first 3 channels visible, last 3 thermal.

        focus: fraction of the central crop used for reliability estimation.
               The search patch produced by sample_target is centred on the
               tracked target, so the central crop is the target neighbourhood.
        """
        arr = np.asarray(image)
        if focus is not None and 0 < focus < 1.0:
            h, w = arr.shape[:2]
            ch, cw = int(h * focus), int(w * focus)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            arr = arr[y0:y0 + ch, x0:x0 + cw]
        q_rgb = self.rgb_quality(arr[..., :3])
        q_tir = self.tir_quality(arr[..., 3:])

        logits = np.array([q_rgb, q_tir], dtype=np.float64) / self.temperature
        logits -= logits.max()
        w = np.exp(logits)
        w /= w.sum()
        # keep both modalities alive; weights sum to 1
        f = self.floor
        w_rgb = f + (1.0 - 2.0 * f) * w[0]
        w_tir = 1.0 - w_rgb
        return q_rgb, q_tir, float(w_rgb), float(w_tir)
