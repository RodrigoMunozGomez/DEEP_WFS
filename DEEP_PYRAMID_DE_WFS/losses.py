# losses.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Any

from DATASET.Zernike import get_zernike, zernike_compose_torch

import torch
import torch.nn as nn


@dataclass(frozen=True)
class CoefLossCfg:
    # metric: On Zernike Vector "rmse" | "mse" | "mae" | On Phi Matrix "std"
    metric: str = "rmse"

    # mode_norm: "raw" | "white"
    mode_norm: str = "raw"

    # mode_power: 0, 1, 2
    mode_power: int = 1

    # numerical epsilon
    eps: float = 1e-8

    # filename for mode_std
    mode_std_filename: str = "mode_std.pt"


class CoefLoss(nn.Module):
    def __init__(
        self,
        cfg: Any,
        n_modes: int = None,
        tel_diameter: int = None,
        tel_resolution: int = None,
        tel_pupil: torch.Tensor = None,
        mode_std: Optional[torch.Tensor] = None,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()

        self.metric = str(getattr(cfg, "metric", "rmse")).lower()
        self.mode_norm = str(getattr(cfg, "mode_norm", "raw")).lower()
        self.mode_power = int(getattr(cfg, "mode_power", 1))
        self.eps = float(getattr(cfg, "eps", 1e-8))

        self._device = device
        self._dtype = dtype

        # ---------- buffers for spatial metrics ----------
        if self.metric == "std":
            if tel_pupil is None:
                raise ValueError("CoefLoss(metric='std'): tel_pupil no puede ser None.")
            if n_modes is None or tel_diameter is None:
                raise ValueError("CoefLoss(metric='std'): n_modes y tel_diameter son requeridos.")

            pupil = tel_pupil
            if device is not None:
                pupil = pupil.to(device)
            if dtype is not None:
                pupil = pupil.to(dtype)

            # asegurar forma [1,H,W]
            if pupil.ndim == 2:
                pupil = pupil.unsqueeze(0)
            elif pupil.ndim == 3 and pupil.shape[0] != 1:
                raise ValueError("tel_pupil debe tener forma [H,W] o [1,H,W].")

            self.register_buffer("tel_pupil", pupil)

            zD, zC = get_zernike(
                tel_pupil.squeeze().detach().cpu(),
                diameter=tel_diameter,
                nModes=n_modes,
                type="torch"
            )

            if device is not None:
                zD = zD.to(device)
                zC = zC.to(device)
            if dtype is not None:
                zD = zD.to(dtype)
                zC = zC.to(dtype)

            self.register_buffer("zDecomposeMat", zD)
            self.register_buffer("zComposeMat", zC)

        # ---------- buffers for white normalization ----------
        if self.mode_norm == "white":
            if mode_std is None:
                raise ValueError("CoefLoss: mode_norm='white' pero mode_std=None.")
            mode_std = mode_std.detach()

            if device is not None:
                mode_std = mode_std.to(device)
            if dtype is not None:
                mode_std = mode_std.to(dtype)

            denom = mode_std.clamp_min(self.eps)
            if self.mode_power != 1:
                denom = denom ** self.mode_power
            self.register_buffer("denom", denom)
        else:
            self.register_buffer("denom", torch.tensor(1.0))

    def _masked_spatial_std(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x:    [B,H,W]
        mask: [1,H,W] o [B,H,W]
        retorna std por muestra: [B]
        """
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.expand(x.shape[0], -1, -1)

        mask = mask.to(dtype=x.dtype, device=x.device)

        n = mask.sum(dim=(-2, -1)).clamp_min(1.0)  # [B]

        mean = (x * mask).sum(dim=(-2, -1)) / n  # [B]
        mean = mean.unsqueeze(-1).unsqueeze(-1)  # [B,1,1]

        var = ((x - mean) ** 2 * mask).sum(dim=(-2, -1)) / n  # [B]
        std = torch.sqrt(var + self.eps)
        return std

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        phi_target: torch.Tensor = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        pred, target: [B,M]
        phi_target:   [B,H,W] o [B,1,H,W]   (requerido si metric='std')
        """
        diff = pred - target

        # ----- raw metrics in coefficient space -----
        mse_raw = (diff ** 2).mean()
        rmse_raw = torch.sqrt(mse_raw + self.eps)

        # ----- whitened metrics -----
        if self.mode_norm == "white":
            d = diff / self.denom
            mse_w = (d ** 2).mean()
            rmse_w = torch.sqrt(mse_w + self.eps)
        else:
            mse_w = torch.tensor(float("nan"), device=pred.device, dtype=pred.dtype)
            rmse_w = torch.tensor(float("nan"), device=pred.device, dtype=pred.dtype)

        # ----- choose loss -----
        if self.metric == "mse":
            loss = mse_w if self.mode_norm == "white" else mse_raw

        elif self.metric == "mae":
            if self.mode_norm == "white":
                loss = torch.abs(diff / self.denom).mean()
            else:
                loss = torch.abs(diff).mean()

        elif self.metric == "rmse":
            loss = rmse_w if self.mode_norm == "white" else rmse_raw

        elif self.metric == "std":
            if phi_target is None:
                raise ValueError("CoefLoss(metric='std'): debes entregar phi_target.")

            # pred -> phi_est
            phi_est = zernike_compose_torch(
                zernike_phi_vector=pred,
                zComposeMat=self.zComposeMat
            )

            # asegurar [B,H,W]
            if phi_est.ndim == 4 and phi_est.shape[1] == 1:
                phi_est = phi_est[:, 0]
            elif phi_est.ndim != 3:
                raise ValueError("phi_est debe tener forma [B,H,W] o [B,1,H,W].")

            if phi_target.ndim == 4 and phi_target.shape[1] == 1:
                phi_target = phi_target[:, 0]
            elif phi_target.ndim != 3:
                raise ValueError("phi_target debe tener forma [B,H,W] o [B,1,H,W].")

            # error espacial dentro de la pupila
            phi_err = (phi_est - phi_target) * self.tel_pupil  # broadcasting [1,H,W]

            # std espacial por muestra y luego promedio batch
            std_batch = self._masked_spatial_std(phi_err, self.tel_pupil)  # [B]
            loss = std_batch.mean()

        else:
            raise ValueError(f"Metric '{self.metric}' no soportada.")

        logs = {
            "rmse_raw": float(rmse_raw.detach().cpu()),
            "rmse_white": float(rmse_w.detach().cpu()) if self.mode_norm == "white" else float("nan"),
            "mse_raw": float(mse_raw.detach().cpu()),
            "mse_white": float(mse_w.detach().cpu()) if self.mode_norm == "white" else float("nan"),
        }

        if self.metric == "std":
            logs["std_spatial"] = float(loss.detach().cpu())

        return loss, logs