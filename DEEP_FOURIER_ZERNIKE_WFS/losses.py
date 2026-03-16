# losses.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class CoefLossCfg:
    # metric: "rmse" | "mse" | "mae"
    metric: str = "rmse"

    # mode_norm: "raw" | "white"
    mode_norm: str = "raw"

    # mode_power: 0, 1, 2  (si white: divide por mode_std**mode_power)
    mode_power: int = 1

    # numérico
    eps: float = 1e-8

    # nombre de archivo para mode_std
    mode_std_filename: str = "mode_std.pt"


class CoefLoss(nn.Module):
    """
    Loss para coeficientes Zernike (pred vs true).
    Soporta:
      - raw: sin normalizar
      - white: normaliza por mode_std**mode_power (std por modo)
    Retorna:
      loss (scalar), logs (dict con rmse_raw/rmse_white)
    """

    def __init__(
        self,
        cfg: Any,  # acepta CoefLossCfg o un objeto config con mismos atributos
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

        if self.mode_norm == "white":
            if mode_std is None:
                raise ValueError("CoefLoss: mode_norm='white' pero mode_std=None.")
            mode_std = mode_std.detach()
            if device is not None:
                mode_std = mode_std.to(device)
            if dtype is not None:
                mode_std = mode_std.to(dtype)

            # denom = mode_std**power, con clamp para seguridad
            denom = mode_std.clamp_min(self.eps)
            if self.mode_power != 1:
                denom = denom ** self.mode_power
            self.register_buffer("denom", denom)
        else:
            self.register_buffer("denom", torch.tensor(1.0))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        pred, target: (B, M)
        """
        diff = pred - target

        # raw metrics
        mse_raw = (diff ** 2).mean()
        rmse_raw = torch.sqrt(mse_raw + self.eps)

        # whitened (si aplica)
        if self.mode_norm == "white":
            d = diff / self.denom  # (B,M)
            mse_w = (d ** 2).mean()
            rmse_w = torch.sqrt(mse_w + self.eps)
        else:
            mse_w = torch.tensor(float("nan"), device=pred.device, dtype=pred.dtype)
            rmse_w = torch.tensor(float("nan"), device=pred.device, dtype=pred.dtype)

        # escoger loss según cfg.metric
        if self.metric == "mse":
            loss = mse_w if self.mode_norm == "white" else mse_raw
        elif self.metric == "mae":
            if self.mode_norm == "white":
                loss = (torch.abs(diff / self.denom)).mean()
            else:
                loss = torch.abs(diff).mean()
        else:  # "rmse" por defecto
            loss = rmse_w if self.mode_norm == "white" else rmse_raw

        logs = {
            "rmse_raw": float(rmse_raw.detach().cpu()),
            "rmse_white": float(rmse_w.detach().cpu()) if self.mode_norm == "white" else float("nan"),
            "mse_raw": float(mse_raw.detach().cpu()),
            "mse_white": float(mse_w.detach().cpu()) if self.mode_norm == "white" else float("nan"),
        }
        return loss, logs
