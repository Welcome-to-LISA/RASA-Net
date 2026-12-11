"""Self-contained final RASA-Net implementation (submission version).

This standalone file contains the exact architecture, source-only calibration/basis
utilities, SH-SDR training augmentation, loss function, and parameter-free
inference-time physics projection of RASA-Net.
It has zero unused experimental toggles and depends only on NumPy and PyTorch.

Summary of the Final Design (ZY1-02D: 8 MSI bands -> 76 HSI bands):
- Active trainable parameters: 90,496 (~0.09 M; zero extra params for physics projection)
- Loss function: pure L1 + 0.1 * SAM_rad (no extra frequency/auxiliary loss terms)
- Training protocol: 20 epochs, 64x64 patches (stride 8), AdamW (lr=1e-3, wd=1e-4),
  CosineAnnealingLR (eta_min=1e-6), EMA (decay=0.99), fixed final-epoch checkpoint
- Inference-time physics projection (parameter-free, inside forward() when eval):
  (1) 64x64 mask-aware global thumbnail Huber-IRLS radiometric self-calibration (g_t, b_t, MAD_b)
  (2) All-8-band isotropic Bayesian low-pass assimilation (sigma_h=0.015, 7x7 Gaussian sigma=2.0)
  (3) Nullspace-safe source-manifold MAP projector I - (mu/(1+mu)) P_null(A) P_perp(U_10)
- Multi-reference inference fusion: standard normalized inverse-DOY-distance weights
- Source-only fitting: source calibration, spectral bases, and the drift envelope use
  the two source dates. Inference calibration uses the target MSI and the source data.

Benchmark Results (ZY1-02D, 6 blocks x 320x320):
- Autumn (high cross-date drift): PSNR=34.48 dB, SAM=2.634 deg, RMSE=0.00898,
  ERGAS=8.46, SSIM=0.9716, CC=0.9867  (w/o infer-time physics: 34.27 dB / 2.664 deg)
- Spring (low cross-date drift):  PSNR=36.39 dB, SAM=2.168 deg, RMSE=0.00668,
  ERGAS=14.76, SSIM=0.9811, CC=0.9928 (w/o infer-time physics: 36.12 dB / 2.177 deg)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# =============================================================================
# Part 1: Source-Only Radiometric Statistics, SH-SDR & Training Objective
# =============================================================================

def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("softplus target must be positive")
    return math.log(math.expm1(value))


def fit_pooled_affine(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    response: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a common per-band gain and bias on valid pixels from both source dates."""
    response = np.asarray(response, dtype=np.float64)
    projected = []
    observed = []
    for mask, sources in observations.values():
        for date in references:
            msi, hsi = sources[date]
            projected.append(response @ hsi[:, mask])
            observed.append(msi[:, mask])
    if not projected:
        raise ValueError("Pooled calibration requires source observations")
    x = np.concatenate(projected, axis=1)
    y = np.concatenate(observed, axis=1).astype(np.float64)
    if x.shape[1] == 0:
        raise ValueError("Pooled calibration requires valid source pixels")
    x_centered = x - x.mean(axis=1, keepdims=True)
    y_centered = y - y.mean(axis=1, keepdims=True)
    gain = (x_centered * y_centered).sum(axis=1) / np.maximum((x_centered**2).sum(axis=1), 1e-12)
    bias = y.mean(axis=1) - gain * x.mean(axis=1)
    return gain.astype(np.float32), bias.astype(np.float32)


def fit_per_date_affine(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    response: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit per-band affine sensor parameters (g_d, b_d) for each source date independently.

    Models M_d ~= g_d * (R @ H_d) + b_d using only valid source-date pixels.
    """
    per_date_ms: dict[str, list[np.ndarray]] = {d: [] for d in references}
    per_date_pr: dict[str, list[np.ndarray]] = {d: [] for d in references}
    for mask, sources in observations.values():
        for d in references:
            ms, hs = sources[d]
            pr = np.tensordot(response, hs, axes=([1], [0]))[:, mask]
            per_date_ms[d].append(ms[:, mask])
            per_date_pr[d].append(pr)

    affine: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in references:
        ms_v = np.concatenate(per_date_ms[d], axis=1)
        pr_v = np.concatenate(per_date_pr[d], axis=1)
        g = ((ms_v - ms_v.mean(1, keepdims=True)) * (pr_v - pr_v.mean(1, keepdims=True))).mean(1) / (
            pr_v.var(1) + 1e-12
        )
        b = ms_v.mean(1) - g * pr_v.mean(1)
        affine[d] = (g.astype(np.float32), b.astype(np.float32))
    return affine


def compute_source_drift_envelope(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    response: np.ndarray,
) -> np.ndarray:
    """Compute per-band relative inter-date gain drift Delta_g strictly from the two source dates."""
    aff = fit_per_date_affine(observations, references, response)
    g0, _ = aff[references[0]]
    g1, _ = aff[references[1]]
    delta_g = np.abs(g1 - g0) / np.maximum(0.5 * (g0 + g1), 0.1)
    return delta_g.astype(np.float32)


def harmonize_source_observations(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    response: np.ndarray,
    pooled_gain: np.ndarray,
    pooled_bias: np.ndarray,
) -> dict[str, tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]]:
    """SH-SDR Step 1: Map source-date MSIs into the common pooled sensor frame A_pooled.

    Eliminates the deterministic inter-date calibration offset between the two source
    dates during training (and harmonizes the known reference MSI at inference), while
    leaving the target-date MSI completely untouched.
    """
    aff = fit_per_date_affine(observations, references, response)
    g_pool = np.asarray(pooled_gain, dtype=np.float32)
    b_pool = np.asarray(pooled_bias, dtype=np.float32)
    harmonized: dict[str, tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
    for block, (mask, sources) in observations.items():
        new_sources: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for d in references:
            ms, hs = sources[d]
            g_d, b_d = aff[d]
            scale = (g_pool / np.maximum(g_d, 1e-4))[:, None, None]
            ms_h = np.clip(scale * (ms - b_d[:, None, None]) + b_pool[:, None, None], 0.0, None)
            new_sources[d] = (ms_h.astype(np.float32), hs)
        harmonized[block] = (mask, new_sources)
    return harmonized


def apply_symmetric_drift_aug(inputs: torch.Tensor, delta_g: torch.Tensor) -> torch.Tensor:
    """SH-SDR Step 2: Symmetric zero-mean target-MSI gain randomization within +/- 0.5 * Delta_g."""
    inputs = inputs.clone()
    bsz = inputs.shape[0]
    half_envelope = delta_g.view(1, 8, 1, 1) * 0.5
    u_g = (torch.rand(bsz, 8, 1, 1, device=inputs.device) * 2.0 - 1.0) * half_envelope
    inputs[:, 8:16] = (inputs[:, 8:16] * (1.0 + u_g)).clamp_min(0.0)
    return inputs


def compute_temporal_difference_basis(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    rank: int = 4,
    seed: int = 42,
    samples_per_block: int = 4096,
) -> np.ndarray:
    """Extract leading q=4 eigenvectors U_delta (76, 4) of centered source-pair HSI differences."""
    rng = np.random.default_rng(seed)
    samples = []
    for mask, sources in observations.values():
        valid = np.flatnonzero(mask.reshape(-1))
        chosen = rng.choice(valid, size=min(samples_per_block, len(valid)), replace=False)
        h0 = sources[references[0]][1].reshape(76, -1)[:, chosen]
        h1 = sources[references[1]][1].reshape(76, -1)[:, chosen]
        samples.append((h1 - h0).T)
    diffs = np.concatenate(samples, axis=0).astype(np.float64)
    centered = diffs - diffs.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(centered) - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    selected = np.argsort(eigenvalues)[::-1][:rank]
    return (eigenvectors[:, selected] * np.sqrt(76.0 / rank)).astype(np.float32)


def compute_static_spectral_basis(
    observations: Mapping[str, tuple[np.ndarray, Mapping[str, tuple[np.ndarray, np.ndarray]]]],
    references: tuple[str, str],
    rank: int = 10,
) -> np.ndarray:
    """Extract leading static orthonormal HSI spectral basis U_spec (76, rank) from source dates."""
    samples = []
    for mask, sources in observations.values():
        for d in references:
            _, hs = sources[d]
            samples.append(hs[:, mask])
    mat = np.concatenate(samples, axis=1).astype(np.float64)
    if mat.shape[1] > 50000:
        idx = np.linspace(0, mat.shape[1] - 1, 50000, dtype=int)
        mat = mat[:, idx]
    u, _, _ = np.linalg.svd(mat, full_matrices=False)
    return u[:, :rank].astype(np.float32)


def hybrid_loss(prediction: torch.Tensor, target: torch.Tensor, sam_weight: float = 0.1) -> torch.Tensor:
    """Standard L1 + 0.1 * SAM_rad reconstruction objective."""
    l1 = F.l1_loss(prediction, target)
    dot = (prediction * target).sum(dim=1)
    norm_p = prediction.square().sum(dim=1).clamp_min(1e-12).sqrt()
    norm_t = target.square().sum(dim=1).clamp_min(1e-12).sqrt()
    cos = (dot / (norm_p * norm_t)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    sam = torch.acos(cos).mean()
    return l1 + sam_weight * sam


def _make_gaussian_kernel_2d(kernel_size: int = 7, sigma: float = 2.0, channels: int = 8) -> torch.Tensor:
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1 = torch.exp(-0.5 * (ax / float(sigma)) ** 2)
    g2 = g1[:, None] * g1[None, :]
    g2 = g2 / g2.sum()
    return g2.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)


def compute_nullspace_subspace_projector(
    sensor: np.ndarray,
    subspace_basis: np.ndarray,
    mu: float = 2.0,
) -> np.ndarray:
    """Source-manifold MAP projector restricted strictly to sensor nullspace N(A).

    Returns P_ns = I - (mu / (1 + mu)) * P_null(A) @ P_perp(U), which satisfies
    A @ P_ns == A identically (zero broadband distortion) and P_ns @ h == h for h in span(U).
    """
    a = np.asarray(sensor, dtype=np.float64)
    u = np.asarray(subspace_basis, dtype=np.float64)
    bands = a.shape[1]
    eye = np.eye(bands, dtype=np.float64)
    p_perp = eye - u @ u.T
    aat = a @ a.T + 1e-10 * np.eye(a.shape[0], dtype=np.float64)
    p_null = eye - a.T @ np.linalg.solve(aat, a)
    weight = float(mu) / (1.0 + float(mu))
    return (eye - weight * (p_null @ p_perp)).astype(np.float32)


def masked_adaptive_pool(
    scene: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    thumb_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask-aware adaptive average pooling to (thumb_size, thumb_size)."""
    bsz, _, h, w = scene.shape
    if valid_mask is None:
        thumb = F.adaptive_avg_pool2d(scene, (thumb_size, thumb_size))
        tmask = torch.ones((bsz, 1, thumb_size, thumb_size), dtype=torch.bool, device=scene.device)
        return thumb, tmask
    m = valid_mask.to(device=scene.device, dtype=scene.dtype)
    if m.ndim == 2:
        m = m.view(1, 1, h, w).expand(bsz, 1, h, w)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    num = F.adaptive_avg_pool2d(scene * m, (thumb_size, thumb_size))
    den = F.adaptive_avg_pool2d(m, (thumb_size, thumb_size))
    thumb = num / den.clamp_min(1e-6)
    tmask = den > 0.5
    return thumb, tmask


@torch.no_grad()
def fit_huber_irls_affine(
    y_pred: torch.Tensor,
    m_obs: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized per-sample, per-band Huber-IRLS affine fit M_obs ~= g * Y_pred + b."""
    bsz, ch, h, w = y_pred.shape
    y = y_pred.reshape(bsz, ch, -1)
    m = m_obs.reshape(bsz, ch, -1)
    if valid_mask is None:
        vm = torch.ones((bsz, 1, h * w), device=y.device, dtype=y.dtype)
    else:
        vm = valid_mask.reshape(bsz, 1, -1).to(device=y.device, dtype=y.dtype)

    w_mat = vm.expand(bsz, ch, -1).clone()
    g = torch.ones((bsz, ch, 1), device=y.device, dtype=y.dtype)
    b = torch.zeros((bsz, ch, 1), device=y.device, dtype=y.dtype)
    nan_val = torch.full_like(y, float("nan"))

    for _ in range(iters):
        w_sum = w_mat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        ym = (w_mat * y).sum(dim=-1, keepdim=True) / w_sum
        mm = (w_mat * m).sum(dim=-1, keepdim=True) / w_sum
        dy = y - ym
        dm = m - mm
        var_y = (w_mat * dy * dy).sum(dim=-1, keepdim=True) / w_sum
        cov_ym = (w_mat * dy * dm).sum(dim=-1, keepdim=True) / w_sum
        g_new = (cov_ym / var_y.clamp_min(1e-6)).clamp(0.5, 2.0)
        g = torch.where(var_y > 1e-6, g_new, torch.ones_like(g_new))
        b = (mm - g * ym).clamp(-0.1, 0.1)

        res = (m - (g * y + b)).abs()
        res_valid = torch.where(vm > 0.5, res, nan_val)
        med_abs = torch.nanmedian(res_valid, dim=-1, keepdim=True).values
        med_abs = torch.nan_to_num(med_abs, nan=1e-3).clamp_min(1e-4)
        delta = 1.5 * 1.4826 * med_abs
        w_hub = torch.where(res <= delta, torch.ones_like(res), delta / res.clamp_min(1e-8))
        w_mat = w_hub * vm

    m_cal = ((m - b) / g.clamp(0.5, 2.0)).clamp(0.0, 1.5)
    err = m_cal - y
    err_valid = torch.where(vm > 0.5, err, nan_val)
    med_e = torch.nanmedian(err_valid, dim=-1, keepdim=True).values
    med_e = torch.nan_to_num(med_e, nan=0.0)
    dev_valid = torch.where(vm > 0.5, (err - med_e).abs(), nan_val)
    mad = 1.4826 * torch.nanmedian(dev_valid, dim=-1).values
    mad = torch.nan_to_num(mad, nan=1e-3).clamp_min(1e-4)
    return g.view(bsz, ch, 1, 1), b.view(bsz, ch, 1, 1), mad


# =============================================================================
# Part 2: Compact Zero-Global-Pooling Building Blocks
# =============================================================================

class LocalZeroCenter(nn.Module):
    """Subtract 5x5 replicate-padded local mean to enforce strict zero-DC detail updates."""

    def __init__(self, kernel_size: int = 5) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.padding = self.kernel_size // 2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padded = F.pad(inputs, (self.padding,) * 4, mode="replicate")
        local_mean = F.avg_pool2d(padded, kernel_size=self.kernel_size, stride=1)
        return inputs - local_mean


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels
        )
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(inputs))


class MultiScaleDepthwiseSeparableConv(nn.Module):
    """Dual-scale depthwise conv (dilation 1 + zero-initialized dilation 2) + pointwise conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, groups=channels)
        self.dw2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.pw = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.dw2.weight)
        nn.init.zeros_(self.dw2.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw1(inputs) + self.dw2(inputs))


class ResidualBlock(nn.Module):
    """Depthwise-separable residual block with NO global-pooling channel attention.

    Omitting global-pooling SE/NSE prevents memorizing patch/date mean radiometric offsets.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = DepthwiseSeparableConv(channels)
        self.act = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.act(self.conv(inputs))


class DualPathStageIn(nn.Module):
    """Separate state embedding (76 ch) and zero-initialized gated evidence embedding (92 ch)."""

    def __init__(self, bands: int = 76, evidence_channels: int = 92, width: int = 96) -> None:
        super().__init__()
        self.state_embed = nn.Conv2d(bands, width, 1)
        self.evidence_embed = nn.Conv2d(evidence_channels, width, 1)
        self.evidence_gate = nn.Conv2d(width, width, 1, groups=width)
        nn.init.zeros_(self.evidence_embed.weight)
        nn.init.zeros_(self.evidence_embed.bias)
        nn.init.zeros_(self.evidence_gate.weight)
        nn.init.zeros_(self.evidence_gate.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        state_feat = self.state_embed(inputs[:, :76])
        ev_feat = self.evidence_embed(inputs[:, 76:])
        gate = torch.sigmoid(self.evidence_gate(ev_feat))
        return F.gelu(state_feat + gate * ev_feat)


# =============================================================================
# Part 3: Final Locked RASA-Net Model (90,496 Active Trainable Parameters)
# =============================================================================

class RASANet(nn.Module):
    """Locked two-stage Predict-Assimilate-Refine network for temporal HSI reconstruction.

    Input shape:  (B, 92, H, W) = concat(msi_reference[8], msi_target[8], hsi_reference[76])
    Output shape: (B, 76, H, W) = reconstructed target HSI
    """

    def __init__(
        self,
        response: np.ndarray,
        gain: np.ndarray,
        bias: np.ndarray,
        temporal_basis: np.ndarray,
        static_basis: np.ndarray,
        *,
        initial_strength: float = 0.05,
        feature_channels: int = 96,
        spectral_rank: int = 12,
        variance_floor: float = 1e-4,
        target_scale: float = 0.02,
        subspace_rank: int = 10,
        subspace_mu: float = 2.0,
        inference_physics_projection: bool = True,
        sigma_h: float = 0.015,
        lp_kernel_size: int = 7,
        lp_sigma: float = 2.0,
        huber_iters: int = 3,
        thumb_size: int = 64,
    ) -> None:
        super().__init__()
        response_t = torch.as_tensor(response, dtype=torch.float32)       # (8, 76)
        gain_t = torch.as_tensor(gain, dtype=torch.float32)               # (8,)
        bias_t = torch.as_tensor(bias, dtype=torch.float32)               # (8,)
        temporal_t = torch.as_tensor(temporal_basis, dtype=torch.float32) # (76, 4)
        static_full = torch.as_tensor(static_basis, dtype=torch.float32)  # (76, >=10)

        # Calibrated linear observation operator S(H) = A H + b, A = diag(g) R
        sensor = gain_t[:, None] * response_t
        self.register_buffer("sensor", sensor)
        self.register_buffer("sensor_bias", bias_t)
        self.register_buffer("temporal_basis", temporal_t)
        # Leading 8 static spectral modes for coupled background covariance B_k
        self.register_buffer("static_basis", static_full[:, :8])

        # Normalized band observability omega_j in [0, 1]
        observability = response_t.sum(dim=0)
        observability = observability / observability.max().clamp_min(1e-8)
        self.register_buffer("curve_observability", observability)

        # Parameter-free inference-time source-manifold MAP projector
        self.inference_physics_projection = bool(inference_physics_projection)
        r_eff = min(int(subspace_rank), static_full.shape[1])
        u_r = static_full[:, :r_eff].detach().cpu().numpy().astype(np.float64)
        if self.inference_physics_projection:
            lhs_inv = compute_nullspace_subspace_projector(
                sensor.detach().cpu().numpy(), u_r, mu=float(subspace_mu)
            )
        else:
            p_null = np.eye(76, dtype=np.float64) - u_r @ u_r.T
            lhs_inv = np.linalg.inv(np.eye(76, dtype=np.float64) + float(subspace_mu) * p_null).astype(np.float32)
        self.register_buffer("subspace_lhs_inv", torch.from_numpy(lhs_inv))

        # Parameter-free inference-time global-local Bayesian assimilation buffers
        self.lp_kernel_size = int(lp_kernel_size)
        self.lp_pad = self.lp_kernel_size // 2
        self.lp_sigma = float(lp_sigma)
        self.huber_iters = int(huber_iters)
        self.thumb_size = int(thumb_size)
        self.register_buffer("lp_kernel", _make_gaussian_kernel_2d(self.lp_kernel_size, self.lp_sigma, channels=8))
        self.register_buffer("sensor_gram", sensor @ sensor.T)
        self.register_buffer("eye8", torch.eye(8, dtype=torch.float32))
        self.register_buffer("sigma_h_buf", torch.tensor(float(sigma_h), dtype=torch.float32))
        self._cached_calib: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        self.stages = 2
        self.feature_channels = int(feature_channels)
        self.spectral_rank = int(spectral_rank)
        self.spectral_update_stages = 1
        self.variance_floor = float(variance_floor)
        self.target_scale = float(target_scale)
        self.softplus = nn.Softplus()

        # 1. RAST: Reference-Anchored Spectral Transition (predicts H^(0) around H_r)
        self.change_encoder = nn.Sequential(nn.Conv2d(8, 32, 1), nn.GELU())
        self.temporal_change = nn.Sequential(
            nn.Conv2d(32, 64, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(64, 128, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(128, 76, 1, bias=False),
        )
        nn.init.zeros_(self.temporal_change[-1].weight)

        self.target_condition = nn.Sequential(
            nn.Conv2d(8, 32, 1),
            nn.GELU(),
            nn.Conv2d(32, 32, 1),
        )
        nn.init.zeros_(self.target_condition[-1].weight)
        nn.init.zeros_(self.target_condition[-1].bias)

        self.reference_curve_operator = nn.Sequential(
            nn.Conv1d(4, 12, 5, padding=2, bias=False),
            nn.GELU(),
            nn.Conv1d(12, 12, 5, padding=2, groups=12, bias=False),
            nn.GELU(),
            nn.Conv1d(12, 1, 1, bias=False),
        )
        nn.init.zeros_(self.reference_curve_operator[-1].weight)

        # 2. Spectral Innovation Assimilation (SIA) parameters
        self.background_variance_raw = nn.Parameter(
            torch.full((self.stages, 76), _inverse_softplus(1.0 - self.variance_floor))
        )
        self.observation_variance_raw = nn.Parameter(
            torch.full((self.stages, 8), _inverse_softplus(0.1 - self.variance_floor))
        )
        self.lowrank_strength_raw = nn.Parameter(
            torch.full((self.stages,), _inverse_softplus(float(initial_strength)))
        )
        self.static_strength_raw = nn.Parameter(
            torch.full((self.stages,), _inverse_softplus(0.05))
        )
        self.radial_assimilation_raw = nn.Parameter(torch.zeros(self.stages))
        self.tangent_assimilation_raw = nn.Parameter(torch.zeros(self.stages))

        # 3. Shared Zero-Global-Pooling Posterior Refiner with Zero-DC Multi-Scale Detail Head
        self.stage_in = DualPathStageIn(76, 92, self.feature_channels)
        self.stage_body = nn.Sequential(
            ResidualBlock(self.feature_channels),
            ResidualBlock(self.feature_channels),
            ResidualBlock(self.feature_channels),
        )
        self.spectral_coefficients = nn.Sequential(
            nn.Conv2d(self.feature_channels, self.spectral_rank, 1), nn.GELU()
        )
        self.spectral_basis = nn.Conv2d(self.spectral_rank, 76, 1, bias=False)
        nn.init.zeros_(self.spectral_basis.weight)
        self.spectral_scale_raw = nn.Parameter(torch.full((1, 76), _inverse_softplus(0.05)))
        self.target_coefficients = nn.Conv2d(8, self.spectral_rank, 1, bias=False)
        nn.init.zeros_(self.target_coefficients.weight)
        self.radial_raw = nn.Parameter(torch.zeros(1, 76))

        self.detail_features = nn.Sequential(
            MultiScaleDepthwiseSeparableConv(self.feature_channels), nn.GELU()
        )
        self.detail_out = nn.Conv2d(self.feature_channels, 76, 1)
        nn.init.zeros_(self.detail_out.weight)
        nn.init.zeros_(self.detail_out.bias)
        self.detail_scale_raw = nn.Parameter(torch.full((self.stages, 76), _inverse_softplus(1.0)))
        self.zero_center = LocalZeroCenter(5)

    def project(self, hsi: torch.Tensor) -> torch.Tensor:
        return torch.einsum("oc,bchw->bohw", self.sensor, hsi) + self.sensor_bias.view(1, 8, 1, 1)

    @staticmethod
    def _spectral_derivative(values: torch.Tensor) -> torch.Tensor:
        padded = torch.cat((values[:, :1], values, values[:, -1:]), dim=1)
        return 0.5 * (padded[:, 2:] - padded[:, :-2])

    def initial_estimate(
        self, msi_reference: torch.Tensor, msi_target: torch.Tensor, hsi_reference: torch.Tensor
    ) -> torch.Tensor:
        relation = (
            self.change_encoder(msi_reference)
            - self.change_encoder(msi_target)
            + self.target_condition(msi_target)
        )
        base_change = self.temporal_change(relation)

        amplitude = (msi_target - msi_reference).square().mean(dim=1, keepdim=True).sqrt()
        mean = hsi_reference.mean(dim=1, keepdim=True)
        scale = hsi_reference.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        shape = (hsi_reference - mean) / scale
        derivative = self._spectral_derivative(shape)
        obs = self.curve_observability.to(base_change).view(1, 76, 1, 1).expand_as(base_change)

        curve = torch.stack((base_change, amplitude * shape, amplitude * derivative, amplitude * obs), dim=2)
        b, bands, ch, h, w = curve.shape
        seq = curve.permute(0, 3, 4, 2, 1).reshape(b * h * w, ch, bands)
        curve_change = self.reference_curve_operator(seq).reshape(b, h, w, bands).permute(0, 3, 1, 2)
        return hsi_reference - base_change - curve_change

    def gain_matrix(self, stage: int) -> torch.Tensor:
        """Closed-form lifting gain K_k = B_k A^T (A B_k A^T + O_k)^(-1) with dynamic-static prior."""
        background = self.softplus(self.background_variance_raw[stage]) + self.variance_floor
        observation = self.softplus(self.observation_variance_raw[stage]) + self.variance_floor

        rho = self.softplus(self.lowrank_strength_raw[stage])
        tau = self.softplus(self.static_strength_raw[stage])
        row_energy = rho * self.temporal_basis.square().sum(dim=1) + tau * self.static_basis.square().sum(dim=1)
        diag_scale = (background / (1.0 + row_energy)).sqrt()

        scaled_dyn = diag_scale[:, None] * self.temporal_basis
        scaled_stat = diag_scale[:, None] * self.static_basis
        b_at = (
            diag_scale.square()[:, None] * self.sensor.T
            + rho * scaled_dyn @ (self.sensor @ scaled_dyn).T
            + tau * scaled_stat @ (self.sensor @ scaled_stat).T
        )
        innovation = self.sensor @ b_at + torch.diag(observation)
        return torch.linalg.solve(innovation, b_at.T).T

    @staticmethod
    def tangent_component(residual: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        denom = spectrum.square().sum(dim=1, keepdim=True).clamp_min(1e-8)
        parallel = (residual * spectrum).sum(dim=1, keepdim=True) / denom
        return residual - parallel * spectrum

    @staticmethod
    def directional_components(
        correction: torch.Tensor, estimate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        denom = estimate.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
        radial = ((correction * estimate).sum(dim=1, keepdim=True) / denom) * estimate
        return radial, correction - radial

    def spectral_update(
        self, features: torch.Tensor, estimate: torch.Tensor, msi_target: torch.Tensor, stage: int
    ) -> torch.Tensor:
        if stage >= self.spectral_update_stages:
            return torch.zeros_like(estimate)
        step = self.softplus(self.spectral_scale_raw[0]).view(1, 76, 1, 1)
        baseline = step * torch.tanh(self.spectral_basis(self.spectral_coefficients(features)))
        chromaticity = msi_target / msi_target.sum(dim=1, keepdim=True).clamp_min(1e-6)
        target_cue = self.target_scale * torch.tanh(self.spectral_basis(self.target_coefficients(chromaticity)))
        tangent = self.tangent_component(target_cue, estimate)
        radial = torch.tanh(self.radial_raw[0]).view(1, 76, 1, 1) * (target_cue - tangent)
        return baseline + tangent + radial

    def detail_update(self, features: torch.Tensor, stage: int) -> torch.Tensor:
        values = self.detail_out(self.detail_features(features))
        step = self.softplus(self.detail_scale_raw[stage]).view(1, 76, 1, 1)
        return step * torch.tanh(self.zero_center(values))

    def forward_backbone(
        self, inputs: torch.Tensor, *, return_stages: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        msi_reference = inputs[:, :8]
        msi_target = inputs[:, 8:16]
        hsi_reference = inputs[:, 16:92]
        msi_difference = msi_reference - msi_target

        estimate = self.initial_estimate(msi_reference, msi_target, hsi_reference)
        stage_outputs = [estimate]

        for stage in range(self.stages):
            msi_residual = msi_target - self.project(estimate)
            gain = self.gain_matrix(stage)
            correction = torch.einsum("co,bohw->bchw", gain, msi_residual)

            radial, tangent = self.directional_components(correction, estimate)
            estimate = (
                estimate
                + torch.tanh(self.radial_assimilation_raw[stage]) * radial
                + torch.tanh(self.tangent_assimilation_raw[stage]) * tangent
            )

            stage_inputs = torch.cat((estimate, correction, msi_residual, msi_difference), dim=1)
            features = self.stage_body(self.stage_in(stage_inputs))
            estimate = (
                estimate
                + self.spectral_update(features, estimate, msi_target, stage)
                + self.detail_update(features, stage)
            )
            stage_outputs.append(estimate)

        if return_stages:
            return estimate, stage_outputs
        return estimate

    @torch.no_grad()
    def estimate_global_calibration(
        self,
        global_inputs: torch.Tensor,
        global_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scene-level Huber-IRLS radiometric self-calibration on a 64x64 global thumbnail."""
        if global_inputs.shape[-2] != self.thumb_size or global_inputs.shape[-1] != self.thumb_size:
            thumb, tmask = masked_adaptive_pool(global_inputs, global_mask, self.thumb_size)
        else:
            thumb, tmask = global_inputs, global_mask
        y_glob = self.project(self.forward_backbone(thumb))
        return fit_huber_irls_affine(y_glob, thumb[:, 8:16], tmask, iters=self.huber_iters)

    @torch.no_grad()
    def calibrate_scene(
        self,
        scene_inputs: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute and cache scene calibration once before seamless tiled inference."""
        calib = self.estimate_global_calibration(scene_inputs, valid_mask)
        self._cached_calib = calib
        return calib

    def clear_scene_calibration(self) -> None:
        self._cached_calib = None

    def isotropic_bayesian_assimilate(
        self,
        h2: torch.Tensor,
        msi_target: torch.Tensor,
        g_t: torch.Tensor,
        b_t: torch.Tensor,
        mad_b: torch.Tensor,
    ) -> torch.Tensor:
        """All-8-band isotropic Bayesian low-pass assimilation using scene empirical variance."""
        bsz = h2.shape[0]
        if g_t.shape[0] == 1 and bsz > 1:
            g_t = g_t.expand(bsz, -1, -1, -1)
            b_t = b_t.expand(bsz, -1, -1, -1)
            mad_b = mad_b.expand(bsz, -1)

        mt_cal = ((msi_target - b_t) / g_t.clamp(0.5, 2.0)).clamp(0.0, 1.5)
        r_loc = mt_cal - self.project(h2)
        r_lp = F.conv2d(F.pad(r_loc, (self.lp_pad,) * 4, mode="reflect"), self.lp_kernel, groups=8)

        sh2 = self.sigma_h_buf.square()
        obs_cov = torch.diag_embed(mad_b.square()) + 1e-7 * self.eye8.unsqueeze(0)
        innov = sh2 * self.sensor_gram.unsqueeze(0) + obs_cov
        rhs = (sh2 * self.sensor).unsqueeze(0).expand(bsz, -1, -1)
        gain_k = torch.linalg.solve(innov, rhs).transpose(1, 2)
        return h2 + torch.einsum("bco,bohw->bchw", gain_k, r_lp)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        global_inputs: Optional[torch.Tensor] = None,
        global_mask: Optional[torch.Tensor] = None,
        return_stages: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs.ndim != 4 or inputs.shape[1] != 92:
            raise ValueError("expected input shape (B, 92, H, W)")

        if return_stages:
            estimate, stage_outputs = self.forward_backbone(inputs, return_stages=True)
        else:
            estimate = self.forward_backbone(inputs, return_stages=False)
            stage_outputs = None

        if not self.training:
            if self.inference_physics_projection:
                if global_inputs is not None:
                    g_t, b_t, mad_b = self.estimate_global_calibration(global_inputs, global_mask)
                elif self._cached_calib is not None:
                    g_t, b_t, mad_b = self._cached_calib
                else:
                    g_t, b_t, mad_b = self.estimate_global_calibration(inputs, global_mask)
                estimate = self.isotropic_bayesian_assimilate(estimate, inputs[:, 8:16], g_t, b_t, mad_b)
            estimate = torch.einsum("cd,bdhw->bchw", self.subspace_lhs_inv, estimate)

        if return_stages:
            return estimate, stage_outputs
        return estimate

    def load_checkpoint(self, ckpt_path: str | Path, map_location: str = "cpu") -> None:
        """Load trainable weights while keeping all source priors built at initialization."""
        state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        parameters = set(dict(self.named_parameters()))
        missing = parameters.difference(state)
        if missing:
            raise RuntimeError(f"Checkpoint is missing trainable parameters: {sorted(missing)}")
        self.load_state_dict({name: state[name] for name in parameters}, strict=False)
        self.clear_scene_calibration()
