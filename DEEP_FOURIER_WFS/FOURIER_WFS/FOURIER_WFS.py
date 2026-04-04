import numpy as np
import torch
import matplotlib.pyplot as plt
from GENERAL_FUNCTIONS.functions_torch import *
from FOURIER_WFS.functions_pyr_torch import *
import torch.nn.functional as F
from GENERAL_FUNCTIONS.camera_noise import *
import torch.nn as nn
import torchvision.transforms.functional as f

def pad2size(
    x: torch.Tensor,
    out_hw: tuple[int, int],
) -> torch.Tensor:
    """
    Zero-padding centrado (o recorte centrado) para tensores (B, M, H, W).

    Parámetros
    ----------
    x : torch.Tensor
        Tensor de entrada con shape (B, M, H, W), real o complejo.
    out_hw : (H_out, W_out)
        Tamaño espacial objetivo.

    Retorna
    -------
    y : torch.Tensor
        Tensor con shape (B, M, H_out, W_out).
    """
    if x.ndim != 4:
        raise ValueError("El tensor debe tener shape (B, M, H, W).")

    B, M, H, W = x.shape
    H_out, W_out = out_hw

    if H_out <= 0 or W_out <= 0:
        raise ValueError("out_hw debe ser positivo.")

    # ---------- RECORTE (si out < in) ----------
    y = x
    if H_out < H:
        dh = (H - H_out) // 2
        y = y[:, :, dh:dh + H_out, :]
        H = H_out

    if W_out < W:
        dw = (W - W_out) // 2
        y = y[:, :, :, dw:dw + W_out]
        W = W_out

    # ---------- PADDING (si out > in) ----------
    pad_h = H_out - H
    pad_w = W_out - W

    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        # F.pad espera (left, right, top, bottom)
        y = F.pad(
            y,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0
        )

    return y

def circular_pupil(n: int, *, device=None, dtype=torch.float32, soft_edge_px: float = 0.0):
    """
    Genera una pupila circular centrada en una matriz n×n, con el radio máximo que cabe.

    - Si soft_edge_px == 0: retorna máscara float 0/1 (borde duro).
    - Si soft_edge_px  > 0: retorna máscara suave en [0,1] con transición coseno.

    Retorna: (pupil, radius_px)
      pupil: (n, n)
      radius_px: float
    """
    if n <= 0:
        raise ValueError("n debe ser > 0")

    # Centro geométrico
    cx = (n - 1) / 2.0
    cy = (n - 1) / 2.0

    # Radio máximo que cabe (hasta el borde más cercano)
    radius_px = min(cx, cy, (n - 1 - cx), (n - 1 - cy))

    y = torch.arange(n, device=device, dtype=torch.float32)
    x = torch.arange(n, device=device, dtype=torch.float32)
    X, Y = torch.meshgrid(x, y, indexing="xy")
    R = torch.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    if soft_edge_px <= 0.0:
        pupil = (R <= radius_px).to(dtype)
        return pupil.unsqueeze(0).unsqueeze(0).to(dtype=dtype)

    # Borde suave: 1 dentro, transición coseno en [r, r+w], 0 fuera
    w = float(soft_edge_px)
    pupil = torch.ones((n, n), device=device, dtype=torch.float32)
    pupil = torch.where(R >= (radius_px + w), torch.zeros_like(pupil), pupil)

    trans = (R > radius_px) & (R < (radius_px + w))
    t = (R[trans] - radius_px) / w  # 0..1
    pupil[trans] = 0.5 * (1.0 + torch.cos(torch.pi * t))  # 1 -> 0 suave

    return pupil.to(dtype)

import torch
import torch.nn as nn

class fourier_wfs(nn.Module):
    def __init__(
        self,
        telescope_resolution = 128,
        telescope_diameter=3.0,
        telescope_samp = 2,
        filter_ratio = 1.0,
        crop_mode = "pupils",
        output_resolution = 128,
        crop_pos_noise = 0,
        crop_size_noise = 0,
        offset = 0,
        pupil_crop_ratio = 1,
        precision= None,
        device="cpu"
    ):
        super().__init__()

        # propagation, crop and resize of the intensity class
        self.precision = precision
        self.device = device
        self.pupil_crop_ratio = pupil_crop_ratio

        self.crop_mode = crop_mode
        self.crop_pos_noise = crop_pos_noise
        self.crop_size_noise = crop_size_noise
        self.offset = offset

        self.telescope_resolution = telescope_resolution
        self.telescope_diameter = telescope_diameter
        self.filter_resolution_total = 2*telescope_samp*telescope_resolution
        self.filter_ratio = filter_ratio
        self.filter_resolution = int(self.filter_ratio * self.filter_resolution_total)
        self.output_resolution = output_resolution


        self.filter_pupil = circular_pupil(self.filter_resolution, device=device, dtype=precision.real)
        self.telescope_pupil = circular_pupil(self.telescope_resolution, device=device, dtype=precision.real)
    
        DE = torch.zeros((self.filter_resolution,self.filter_resolution),
                 dtype=precision.real, device=device)
        self.DE = nn.Parameter(DE)

        self.mask = None
        self.create_mask()

        self.piston_wfs = self.propagate(pupil=self.telescope_pupil, phi = self.telescope_pupil)
        
    def get_de_phase(self):
        DE_pad = pad2size(
            self.DE.unsqueeze(0).unsqueeze(0),
            (self.filter_resolution_total, self.filter_resolution_total)
        ).squeeze(0).squeeze(0)
        return DE_pad

    def create_mask(self):
        DE_pad = pad2size(self.DE.unsqueeze(0).unsqueeze(0), (self.filter_resolution_total, self.filter_resolution_total))
        DE_mask = torch.exp(1j * DE_pad)
        self.mask = torch.angle(DE_mask.detach())

        return DE_mask
    
    def get_crop_mask(self) -> torch.Tensor:
        """
        Máscara binaria en el plano full-resolution de salida.
        1 dentro del crop que luego usa crop_pupil, 0 fuera.
        Retorna shape [1, 1, H, W].
        """
        H = self.filter_resolution_total
        W = self.filter_resolution_total

        mask = torch.zeros(
            (1, 1, H, W),
            dtype=self.precision.real,
            device=self.device
        )

        crop_pos_noise = 0
        crop_size_noise = 0

        mid = (self.filter_resolution_total // 2) + crop_pos_noise
        offset = (int(self.telescope_resolution * self.pupil_crop_ratio) // 2) + crop_size_noise + self.offset

        mask[..., mid-offset:mid+offset, mid-offset:mid+offset] = 1.0
        return mask

    def roi_efficiency_loss(self, I_full: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Penaliza energía fuera del crop.
        I_full: [B,1,H,W] intensidad antes del crop.
        Retorna:
            loss_roi : escalar
            eta      : fracción media de energía dentro del crop
        """
        roi_mask = self.get_crop_mask()  # [1,1,H,W]

        E_in = (I_full * roi_mask).sum(dim=(-2, -1))          # [B,1]
        E_tot = I_full.sum(dim=(-2, -1)) + eps                # [B,1]

        eta = E_in / E_tot                                    # [B,1]
        loss_roi = (1.0 - eta).mean()                         # escalar

        return loss_roi, eta.mean()

    def propagate(self, phi, pupil,return_both = False,no_crop = False):
        """
        phi:   [B, 1, N, N]
        pupil: [1, 1, N, N] o [B, 1, N, N]
        Retorna:
        I:     [B, 1, R, R]   con R = self.resolution
        """        
        
        # Campo complejo en la pupila
        field = pupil * torch.exp(1j * phi * pupil)   # broadcasting soporta pupil [1,1,N,N]

        # Padding batch-aware
        field_pad = pad2size(field, (self.filter_resolution, self.filter_resolution))  # [B,1,R,R]

        # FFT2 sobre las dos últimas dimensiones
        psf = torch.fft.fftshift(
            torch.fft.fft2(field_pad, dim=(-2, -1)),
            dim=(-2, -1)
        )  # [B,1,R,R]
        de_mask = self.create_mask()
        wfs_psf = psf * de_mask

        prop = torch.fft.fft2(wfs_psf, dim=(-2, -1))
        I = torch.abs(prop) ** 2
        I_crop = self.crop_pupil(I)
        I_resized = self.resize_tensor(I_crop, M = self.output_resolution)
        if no_crop is True:
            return I
        if return_both is True:
            return I,I_resized

        return I_resized
    
    def __call__(self, phi, pupil):
        return self.propagate(phi, pupil)
    
    def crop_pupil(self, intensity:torch.Tensor) -> torch.tensor:
        crop_pos_noise = 0#np.random.randint(-1*self.crop_pos_noise,self.crop_pos_noise)
        crop_size_noise = 0#np.random.randint(-1*self.crop_size_noise,self.crop_size_noise)

        mid = (self.filter_resolution_total // 2) + crop_pos_noise
        offset = (int(self.telescope_resolution*self.pupil_crop_ratio)// 2) + crop_size_noise + self.offset
        return intensity[...,mid-offset:mid+offset,mid-offset:mid+offset]
    def resize_tensor(self,x: torch.Tensor, M: int, mode: str = "bilinear") -> torch.Tensor:
        return f.resize(x,(M,M),antialias=True)