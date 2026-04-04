import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PYRAMID_DE.functions_pyr_torch import *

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


class Pyramid_DE(nn.Module):
    def __init__(
            self,
            telescope_resolution = 128,
            telescope_diameter = 3.0,
            telescope_samp = 2,
            output_resolution = 128,
            filter_ratio = 1.0,
            nHeads = 4,
            alpha = 2.4,
            crop_mode = "pupils",
            crop_pos_noise = 0,
            crop_size_noise = 0,
            offset = 0,
            wavelength = 635e-9,
            pixel_pitch = 3.74e-6,
            precision = None,
            device = "cpu",
            ):
        super().__init__()
        self.precision = precision
        self.device = device

        self.crop_mode = crop_mode
        self.crop_pos_noise = crop_pos_noise
        self.crop_size_noise = crop_size_noise
        self.offset = offset

        self.telescope_resolution = telescope_resolution
        self.telescope_diameter = telescope_diameter
        self.telescope_samp = telescope_samp
        self.output_resolution = output_resolution

        self.filter_resolution_total = 2* telescope_samp * telescope_resolution
        self.filter_ratio = filter_ratio
        self.filter_resolution = int(self.filter_ratio * self.filter_resolution_total)


        self.nHeads = nHeads
        self.alpha = alpha
        self.wavelength = wavelength
        self.pixel_pitch = pixel_pitch
        
        self.telescope_pupil = circular_pupil(telescope_resolution,device=self.device,dtype=precision.real)
        self.pyramid_mask = fourier_geometry(alpha=self.alpha, 
                                             nhead=self.nHeads, 
                                             nPx = self.filter_resolution,
                                             wvl = self.wavelength * 1e9,
                                             ps = self.pixel_pitch * 1e9,
                                             precision = self.precision,
                                             device = self.device
                                             )
        
        self.pyramid_mask_phasor = pad2size(self.pyramid_mask,(self.filter_resolution_total,self.filter_resolution_total))


        DE = torch.zeros((self.filter_resolution,self.filter_resolution),dtype =precision.real, device = device)
        self.DE = nn.Parameter(DE)

        self.pyramid_mask_angle = torch.angle(self.pyramid_mask_phasor)

        self.coords, self.crop_sizes = predict_pupil_centers_m(
            alpha_deg=alpha,
            fovPx=self.filter_resolution_total,
            ps_m=self.pixel_pitch,
            wvl_m=self.wavelength,
            nhead=self.nHeads,
            pupil_diam_px=self.telescope_resolution,
            offset_px=self.offset,
            device=self.device,
            return_crop_sizes=True,
        )

        self.get_piston_wfs()

    def get_piston_wfs(self):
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
        self.DE_mask_angle = torch.angle(DE_mask.detach())
        self.WFS_mask_angle = torch.angle(DE_mask.detach()*self.pyramid_mask)
        return DE_mask* self.pyramid_mask
    
    def get_crop_mask(self) -> torch.Tensor:
        """
        Máscara binaria en el plano full-resolution de salida.
        1 dentro del crop que luego usa crop_pupil, 0 fuera.

        Retorna shape [1, 1, H, W].

        Esta versión reproduce la misma geometría de crop_pupil,
        incluyendo padding y offsets por cara.
        """
        H = self.filter_resolution_total
        W = self.filter_resolution_total
        N = self.coords.shape[0]

        crop_sizes = np.asarray(self.crop_sizes, dtype=np.int64).reshape(-1)
        if crop_sizes.shape[0] != N:
            raise ValueError("self.crop_sizes debe tener el mismo largo que self.coords")

        # Si ya corriste crop_pupil antes, usa exactamente ese estado
        if hasattr(self, "_last_crop_max_size"):
            max_size = int(self._last_crop_max_size)
            max_half = int(self._last_crop_max_half)
            dx_all = self._last_crop_dx
            dy_all = self._last_crop_dy
        else:
            # fallback determinista sin ruido, por si llamas get_crop_mask antes
            max_size = int(np.max(crop_sizes))
            if max_size % 2 != 0:
                max_size += 1
            max_half = max_size // 2

            dx_all = torch.zeros(N, dtype=torch.int64)
            dy_all = torch.zeros(N, dtype=torch.int64)

        # Construimos la máscara en espacio padded, igual que crop_pupil
        mask_pad = torch.zeros(
            (1, 1, H + 2 * max_half, W + 2 * max_half),
            dtype=self.precision.real,
            device=self.device
        )

        for n in range(N):
            size_n = max_size   # mantengo tu lógica actual
            if size_n % 2 != 0:
                size_n += 1
            half_n = size_n // 2

            dx_n = int(dx_all[n].item()) if isinstance(dx_all[n], torch.Tensor) else int(dx_all[n])
            dy_n = int(dy_all[n].item()) if isinstance(dy_all[n], torch.Tensor) else int(dy_all[n])

            x = int(self.coords[n, 0]) + dx_n
            y = int(self.coords[n, 1]) + dy_n

            x_pad = x + max_half
            y_pad = y + max_half

            mask_pad[:, 0,
                y_pad - half_n:y_pad + half_n,
                x_pad - half_n:x_pad + half_n
            ] = 1.0

        # quitar padding para volver a [H, W]
        mask = mask_pad[:, :, max_half:max_half + H, max_half:max_half + W]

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

        E_in = (I_full * roi_mask)
        E_in = (E_in).sum(dim=(-2, -1))          # [B,1]
        E_tot = I_full.sum(dim=(-2, -1)) + eps                # [B,1]

        eta = E_in / E_tot                                    # [B,1]
        loss_roi = (1.0 - eta).mean()                         # escalar

        return loss_roi, eta.mean()


    def propagate(self, phi, pupil, no_crop = False,return_both = False):
        """
        phi:   [B, 1, N, N]
        pupil: [1, 1, N, N] o [B, 1, N, N]
        Retorna:
        I:     [B, 1, R, R]   con R = self.resolution
        """
        # Campo complejo en la pupila
        field = pupil * torch.exp(1j * phi * pupil)   # broadcasting soporta pupil [1,1,N,N]

        # Padding batch-aware
        field_pad = pad2size(field, (self.filter_resolution_total, self.filter_resolution_total))  # [B,1,R,R]

        # FFT2 sobre las dos últimas dimensiones
        psf = torch.fft.fftshift(
            torch.fft.fft2(field_pad, dim=(-2, -1)),
            dim=(-2, -1)
        )  # [B,1,R,R]
        wfs_psf = psf * self.create_mask()
        prop = torch.fft.fft2(wfs_psf, dim=(-2, -1))
        I_full = torch.abs(prop) ** 2


        if no_crop is False:
            if return_both:
                I_crop = self.crop_pupil(I_full)
                I_resized = self.resize_tensor(I_crop, M = self.output_resolution)
                return I_full, I_resized
            if self.crop_mode == "pupils":
                I_crop = self.crop_pupil(I_full)
                I_resized = self.resize_tensor(I_crop, M = self.output_resolution)
                return I_resized
        else:
            return I_full
        
    def resize_tensor(self,x: torch.Tensor, M: int, mode: str = "bilinear") -> torch.Tensor:
        return F.interpolate(x, size=(M, M), mode=mode, align_corners=False if mode in ("bilinear", "bicubic", "trilinear", "linear") else None)
    
    def crop_pupil(self, intensity: torch.Tensor) -> torch.Tensor:
        """
        intensity: [B, 1, H, W]

        Usa:
        - self.coords[:,0] = x
        - self.coords[:,1] = y
        - self.crop_sizes[n] = lado del crop n
        """
        B, C, H, W = intensity.shape
        N = self.coords.shape[0]

        crop_sizes = np.asarray(self.crop_sizes, dtype=np.int64).reshape(-1)
        if crop_sizes.shape[0] != N:
            raise ValueError("self.crop_sizes debe tener el mismo largo que self.coords")

        # -------- tamaño máximo usado en esta llamada --------
        size_noise = 0
        if self.crop_size_noise > 0:
            size_noise = int(
                torch.randint(
                    -self.crop_size_noise,
                    self.crop_size_noise + 1,
                    (1,),
                    device=intensity.device
                ).item()
            )

        self.max_size = int(np.max(crop_sizes)) + size_noise
        if self.max_size < 1:
            self.max_size = 1
        if self.max_size % 2 != 0:
            self.max_size += 1

        self.max_half = self.max_size // 2

        # -------- padding exactamente como en tu código --------
        intensity_pad = F.pad(
            intensity,
            (self.max_half, self.max_half, self.max_half, self.max_half),
            mode="constant",
            value=0.0
        )

        crops = torch.zeros(
            (B, N, self.max_size, self.max_size),
            device=intensity.device,
            dtype=intensity.dtype
        )

        # -------- guardar offsets usados realmente --------
        dx_all = torch.zeros(N, dtype=torch.int64, device=intensity.device)
        dy_all = torch.zeros(N, dtype=torch.int64, device=intensity.device)

        for n in range(N):
            size_n = self.max_size   # mantengo tu lógica actual
            if size_n % 2 != 0:
                size_n += 1
            half_n = size_n // 2

            if self.crop_pos_noise > 0:
                dx_n = int(torch.randint(
                    -self.crop_pos_noise,
                    self.crop_pos_noise + 1,
                    (1,),
                    device=intensity.device
                ).item())
                dy_n = int(torch.randint(
                    -self.crop_pos_noise,
                    self.crop_pos_noise + 1,
                    (1,),
                    device=intensity.device
                ).item())
            else:
                dx_n = 0
                dy_n = 0

            dx_all[n] = dx_n
            dy_all[n] = dy_n

            x = int(self.coords[n, 0]) + dx_n
            y = int(self.coords[n, 1]) + dy_n

            # pasar al sistema padded
            x_pad = x + self.max_half
            y_pad = y + self.max_half

            crop = intensity_pad[:, 0,
                y_pad - half_n:y_pad + half_n,
                x_pad - half_n:x_pad + half_n
            ]

            start = (self.max_size - size_n) // 2
            end = start + size_n
            crops[:, n, start:end, start:end] = crop

        # Guardar el estado exacto del último crop
        self._last_crop_dx = dx_all.detach().cpu()
        self._last_crop_dy = dy_all.detach().cpu()
        self._last_crop_max_size = int(self.max_size)
        self._last_crop_max_half = int(self.max_half)
        self._last_crop_H = int(H)
        self._last_crop_W = int(W)

        return crops


    def __call__(self, phi, pupil):
        return self.propagate(phi, pupil)