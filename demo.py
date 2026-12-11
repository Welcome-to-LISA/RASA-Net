"""End-to-end runnable demo for RASA-Net on synthetic ZY1-02D-format imagery.

Demonstrates the complete leak-free workflow using only PyTorch and NumPy:
1. Source-only radiometric harmonization and drift envelope estimation (SH-SDR)
2. Dynamic temporal-difference and static spectral SVD prior extraction
3. RASA-Net instantiation and trainable parameter count verification (90,496)
4. Bidirectional source-pair training with symmetric drift randomization
5. Parameter-free inference calibration, null-space regularization, and
   inverse day-of-year-distance multi-reference fusion.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from rasa_net import (
    RASANet,
    apply_symmetric_drift_aug,
    compute_source_drift_envelope,
    compute_static_spectral_basis,
    compute_temporal_difference_basis,
    fit_pooled_affine,
    harmonize_source_observations,
    hybrid_loss,
)


def make_synthetic_zy1_srf(n_msi: int = 8, n_hsi: int = 76) -> np.ndarray:
    """Create a smooth normalized 8x76 synthetic spectral response matrix R."""
    centers = np.linspace(5, n_hsi - 6, n_msi)
    bands = np.arange(n_hsi, dtype=np.float32)
    srf = np.exp(-0.5 * ((bands[None, :] - centers[:, None]) / 3.8) ** 2)
    srf /= srf.sum(axis=1, keepdims=True)
    return srf.astype(np.float32)


def make_synthetic_scene(
    srf: np.ndarray, h: int = 64, w: int = 64, seed: int = 42
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Generate two source HSI-MSI pairs and one drifted target MSI + ground-truth HSI."""
    rng = np.random.default_rng(seed)
    n_hsi = srf.shape[1]
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    wl = np.linspace(0, 1, n_hsi, dtype=np.float32)

    # Smooth synthetic reflectance endmembers (water, soil, vegetation)
    e1 = 0.05 + 0.04 * np.exp(-4.0 * wl)
    e2 = 0.12 + 0.18 * wl
    e3 = 0.04 + 0.35 / (1.0 + np.exp(-16.0 * (wl - 0.45)))
    endmembers = np.stack([e1, e2, e3], axis=0)  # (3, 76)

    a1 = np.clip(0.5 * (1 - xx) + 0.2 * np.sin(3 * yy), 0.05, 0.9)
    a2 = np.clip(0.4 * yy + 0.15 * np.cos(4 * xx), 0.05, 0.9)
    a3 = np.clip(1.0 - a1 - a2, 0.05, 0.9)
    abund = np.stack([a1, a2, a3], axis=0)
    abund = (abund / abund.sum(axis=0, keepdims=True)).astype(np.float32)

    base_hsi = np.tensordot(endmembers, abund, axes=([0], [0]))  # (76, H, W)
    # Two source dates + unseen target date phenological shifts
    hsi_s1 = np.clip(base_hsi + rng.normal(0, 0.002, base_hsi.shape), 0.01, 0.9).astype(np.float32)
    hsi_s2 = np.clip(base_hsi * (1.0 + 0.08 * wl[:, None, None]) + rng.normal(0, 0.002, base_hsi.shape), 0.01, 0.9).astype(np.float32)
    hsi_tgt = np.clip(base_hsi * (1.0 + 0.14 * np.sin(np.pi * wl)[:, None, None]), 0.01, 0.9).astype(np.float32)

    # Simulate realistic inter-date radiometric gain/offset drift in MSIs
    def proj(hsi: np.ndarray, gain: np.ndarray, bias: np.ndarray) -> np.ndarray:
        msi = np.tensordot(srf, hsi, axes=([1], [0]))
        return np.clip(gain[:, None, None] * msi + bias[:, None, None], 0.0, 1.0).astype(np.float32)

    msi_s1 = proj(hsi_s1, np.linspace(0.96, 1.04, 8), np.full(8, 0.004))
    msi_s2 = proj(hsi_s2, np.linspace(1.05, 0.94, 8), np.full(8, -0.003))
    msi_tgt = proj(hsi_tgt, np.linspace(1.08, 0.92, 8), np.full(8, 0.006))
    mask = np.ones((h, w), dtype=bool)
    return [hsi_s1, hsi_s2], [msi_s1, msi_s2], msi_tgt, hsi_tgt, mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    selected = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if selected == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    device = torch.device(selected)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    print(f"Running RASA-Net synthetic demo on {device}...")

    srf = make_synthetic_zy1_srf(8, 76)
    src_hsis, src_msis, tgt_msi, tgt_hsi, mask = make_synthetic_scene(srf, h=64, w=64)

    references = ("source_1", "source_2")
    source_pairs = dict(zip(references, zip(src_msis, src_hsis, strict=True), strict=True))
    observations = {"scene": (mask, source_pairs)}
    # Fit and harmonize using the two source dates only.
    pooled_gain, pooled_bias = fit_pooled_affine(observations, references, srf)
    harmonized = harmonize_source_observations(observations, references, srf, pooled_gain, pooled_bias)
    sh_msis = [harmonized["scene"][1][date][0] for date in references]
    drift_env = compute_source_drift_envelope(observations, references, srf)
    print(f"Mean relative inter-source drift Delta_m: {drift_env.mean() * 100:.2f}%")

    # 2. Dynamic & static source spectral subspaces
    u_dyn = compute_temporal_difference_basis(observations, references, rank=4)
    u_stat = compute_static_spectral_basis(observations, references, rank=10)

    # 3. Build RASA-Net and verify parameter count
    model = RASANet(
        response=srf,
        gain=pooled_gain,
        bias=pooled_bias,
        temporal_basis=u_dyn,
        static_basis=u_stat,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params != 90_496:
        raise RuntimeError(f"Unexpected parameter count: {n_params}")
    print(f"Active trainable parameters: {n_params:,} ({n_params / 1e6:.2f} M)")

    # 4. Bidirectional source-pair training with SH-SDR augmentation
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    drift_t = torch.from_numpy(drift_env).to(device)
    pairs = [
        (sh_msis[0], sh_msis[1], src_hsis[0], src_hsis[1]),
        (sh_msis[1], sh_msis[0], src_hsis[1], src_hsis[0]),
    ]
    model.train()
    for step in range(4):
        m_ref, m_tgt, h_ref, h_tgt = pairs[step % 2]
        m_ref_t = torch.from_numpy(m_ref).unsqueeze(0).to(device)
        m_tgt_t = torch.from_numpy(m_tgt).unsqueeze(0).to(device)
        h_ref_t = torch.from_numpy(h_ref).unsqueeze(0).to(device)
        h_tgt_t = torch.from_numpy(h_tgt).unsqueeze(0).to(device)
        x = apply_symmetric_drift_aug(torch.cat([m_ref_t, m_tgt_t, h_ref_t], dim=1), drift_t)

        optimizer.zero_grad()
        pred = model(x)
        loss = hybrid_loss(pred, h_tgt_t)
        loss.backward()
        optimizer.step()
        print(f"  Train step {step + 1}/4 | MAE+0.1*SAM loss = {loss.item():.5f}")

    # 5. Parameter-free inference calibration + inverse-DOY-distance fusion
    model.eval()
    doy_distances = np.array([14.0, 46.0], dtype=np.float32)  # example source-target DOY gaps
    weights = (1.0 / doy_distances) / np.sum(1.0 / doy_distances)

    tgt_msi_t = torch.from_numpy(tgt_msi).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    fused = tgt_msi_t.new_zeros((1, srf.shape[1], *tgt_msi_t.shape[-2:]))

    with torch.no_grad():
        for w_ref, m_ref, h_ref in zip(weights, sh_msis, src_hsis, strict=True):
            x_ref = torch.cat(
                [
                    torch.from_numpy(m_ref).unsqueeze(0).to(device),
                    tgt_msi_t,
                    torch.from_numpy(h_ref).unsqueeze(0).to(device),
                ],
                dim=1,
            )
            model.calibrate_scene(x_ref, valid_mask=mask_t)
            pred_ref = model(x_ref)
            model.clear_scene_calibration()
            fused += float(w_ref) * pred_ref

    if not torch.isfinite(fused).all():
        raise RuntimeError("The synthetic reconstruction contains non-finite values")
    mae = torch.mean(torch.abs(fused.cpu() - torch.from_numpy(tgt_hsi).unsqueeze(0))).item()
    print(f"Inference succeeded! Output shape: {tuple(fused.shape)} | Demo MAE: {mae:.5f}")


if __name__ == "__main__":
    main()
