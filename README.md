# RASA-Net

PyTorch implementation accompanying **Reference-Anchored Spectral Assimilation for Temporal Hyperspectral Reconstruction**.

Zihan Ma, Haoyang Yu, Mengqiu Wang, Ke Zheng, Jiaochan Hu, and Jicheng Wang. Correspondence `yuhy@dlmu.edu.cn` and `hujc@dlmu.edu.cn`.

## Overview

RASA-Net reconstructs a target-date hyperspectral image (HSI) from two source-date HSI–MSI pairs and an eight-band target-date multispectral image (MSI) on the same spatial grid. The model has 90,496 trainable parameters.

- **Reference-Anchored Spectral Transition (RAST)** estimates a spectral change from each reference.
- **Spectral Innovation Assimilation (SIA)** uses target-MSI residuals and source spectral subspaces to refine reflectance magnitude and shape.
- **Source-Harmonized Symmetric Drift Randomization (SH-SDR)** addresses MSI drift during training. Parameter-free inference calibration uses the available target MSI and source spectral priors.

![RASA-Net architecture](assets/fig1_rasa_architecture.png)

*Figure 1. (a) Overall architecture of RASA-Net. (b) Inference phase with day-of-year weighting over the two reference branches. (c) RAST. (d) SIA. (e) Refiner.*
## Installation

Use a clean Python 3.10 or later environment, then install PyTorch and NumPy via the dependency file.

```bash
python -m pip install -r requirements.txt
python -c "from rasa_net import RASANet; print(RASANet.__name__)"
```

## Input contract

Use co-registered, channel-first reflectance arrays. Each source date supplies an MSI of shape `(8, H, W)` and an HSI of shape `(76, H, W)`. The target supplies MSI of shape `(8, H, W)`. Supply a Boolean valid-pixel mask of shape `(H, W)` and an `(8, 76)` spectral response matrix whose rows and columns match the MSI and HSI band order.

The following example assumes that `srf`, the two source pairs, `target_msi`, `valid`, `checkpoint`, and the two source-to-target day-of-year gaps are available. The same observation mapping supports multiple blocks.

```python
import numpy as np
import torch

from rasa_net import (
    RASANet,
    compute_static_spectral_basis,
    compute_temporal_difference_basis,
    fit_pooled_affine,
    harmonize_source_observations,
)

references = ("source_1", "source_2")
observations = {
    "block": (valid, {
        "source_1": (msi_1, hsi_1),
        "source_2": (msi_2, hsi_2),
    })
}
gain, bias = fit_pooled_affine(observations, references, srf)
harmonized = harmonize_source_observations(observations, references, srf, gain, bias)
temporal = compute_temporal_difference_basis(observations, references)
static = compute_static_spectral_basis(observations, references)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RASANet(srf, gain, bias, temporal, static).to(device)
model.load_checkpoint(checkpoint)
model.eval()

def batch(array):
    return torch.as_tensor(array, dtype=torch.float32, device=device).unsqueeze(0)

gaps = np.maximum(np.abs(np.asarray(day_of_year_gaps, dtype=float)), 1.0)
weights = 1.0 / gaps
weights /= weights.sum()
mask = torch.as_tensor(valid, dtype=torch.bool, device=device).unsqueeze(0)

with torch.inference_mode():
    branches = []
    for date in references:
        ref_msi, ref_hsi = harmonized["block"][1][date]
        inputs = torch.cat((batch(ref_msi), batch(target_msi), batch(ref_hsi)), dim=1)
        model.calibrate_scene(inputs, valid_mask=mask)
        try:
            branches.append(model(inputs))
        finally:
            model.clear_scene_calibration()
    target_hsi = sum(float(w) * branch for w, branch in zip(weights, branches, strict=True))
```

For training, exchange the two source dates to form both directions of supervision. `apply_symmetric_drift_aug` operates on the concatenated `(B, 92, H, W)` input, and `hybrid_loss` implements the MAE and SAM objective. For tiled inference, cache calibration once per reference and scene, reuse it across that branch's tiles, and clear it before switching reference.

`load_checkpoint` restores the trainable weights and retains the sensor calibration and priors supplied when constructing the model. It accepts a raw PyTorch state dictionary.

## Reported ZY1-02D benchmarks

Results are the manuscript's means over six 320 × 320 blocks from the Liaohe River delta on a 30 m grid.

| Setting | PSNR (dB) ↑ | SAM (°) ↓ | RMSE ↓ | ERGAS ↓ | SSIM ↑ | CC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Autumn | 34.48 | 2.634 | 0.0090 | 8.46 | 0.9716 | 0.9867 |
| Spring | 36.39 | 2.168 | 0.0067 | 14.76 | 0.9811 | 0.9928 |

The autumn references were acquired on 2022-10-22 and 2023-09-20, with 2022-09-06 held out. The spring references were acquired on 2021-03-25 and 2021-04-14, with 2022-03-19 held out. Reproducing these satellite results requires the co-registered benchmark observations, sensor response, and experiment setup.

## Files

| Path | Contents |
| --- | --- |
| [`rasa_net.py`](rasa_net.py) | Model, source calibration and spectral priors, SH-SDR, loss, and inference calibration |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Citation

```bibtex
@unpublished{ma2026rasanet,
  author = {Ma, Zihan and Yu, Haoyang and Wang, Mengqiu and Zheng, Ke and Hu, Jiaochan and Wang, Jicheng},
  title  = {Reference-Anchored Spectral Assimilation for Temporal Hyperspectral Reconstruction},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

The code is provided under the [MIT License](LICENSE).
