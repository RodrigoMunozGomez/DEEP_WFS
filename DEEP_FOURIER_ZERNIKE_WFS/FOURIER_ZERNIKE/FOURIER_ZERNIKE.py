import numpy as np
import torch
import matplotlib.pyplot as plt
from GENERAL_FUNCTIONS.functions_torch import *
from FOURIER_ZERNIKE.functions_pyr_torch import *
import torch.nn.functional as F
from GENERAL_FUNCTIONS.camera_noise import *
import torch.nn as nn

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

import numpy as np
import torch
def zernIndex(mode_j):
    n = int((-1.+np.sqrt(8*(mode_j-1)+1))/2.)
    p = (mode_j-(n*(n+1))/2.)
    k = n % 2
    m = int((p+k)/2.)*2 - k
    if m != 0:
        if mode_j % 2 == 0:
            s = 1
        else:
            s = -1
        m *= s
    return [n, m]
def zernikeRadialFunc(n, m, r):
    try:
        factorial = np.math.factorial
    except:
        import scipy
        factorial = scipy.special.factorial
    R = np.zeros(r.shape)
    for i in range(0, int((n - m) / 2) + 1):
        R += np.array(r**(n - 2 * i) * (((-1)**(i)) *
                                        factorial(n - i)) /
                        (factorial(i) *
                            factorial(int(0.5 * (n + m) - i)) *
                            factorial(int(0.5 * (n - m) - i))),
                        dtype='float')
    return R
def get_zernike(pupil, diameter, nModes, remove_piston=1,type="numpy"):
    resolution = pupil.shape[0]
    pupilLogical = np.where(np.reshape(pupil, resolution*resolution) > 0)
    X,Y = np.where(pupil > 0)
    X = (X-(resolution + resolution %
        2-1)/2) / resolution * diameter
    Y = (Y-(resolution + resolution %
            2-1)/2) / resolution * diameter
    
    R = np.sqrt(X**2 + Y**2)
    R = R/R.max()
    theta = np.arctan2(Y,X)
    outFullRes = np.zeros([resolution**2,nModes])

    for i in range(remove_piston,nModes + remove_piston):
        n, m = zernIndex(i+1)
        if m == 0:
            Z = np.sqrt(n+1) * zernikeRadialFunc(n, 0, R)
        else:
            if m > 0:  # j is even
                Z = np.sqrt(2*(n+1)) * zernikeRadialFunc(n,
                                                    m, R) * np.cos(m * theta)
            else:  # i is odd
                m = abs(m)
                Z = np.sqrt(2*(n+1)) * zernikeRadialFunc(n,
                                                    m, R) * np.sin(m * theta)
        # if n!=0 and m!=0:
        if n != 0:
            Z -= Z.mean()
            Z *= (1/np.std(Z))
        outFullRes[pupilLogical, i-remove_piston] = Z
    outFullRes = np.reshape(
    outFullRes, [resolution, resolution, nModes])
    zDecomposeMat = np.linalg.pinv(outFullRes.reshape(resolution**2,nModes)) # generar matriz para descompocicion en zernike
    zComposeMat = outFullRes # matriz de modos para mapear coeficientes

    if type == "torch":
        zDecomposeMat, zComposeMat = torch.from_numpy(zDecomposeMat), torch.from_numpy(zComposeMat)
    return zDecomposeMat, zComposeMat
def zernike_decompose_np(phi, zDecomposeMat):
    return zDecomposeMat@phi.reshape(-1)
def zernike_compose_np(zernike_phi_vector, zComposeMat):
    return zComposeMat@zernike_phi_vector

def zernike_decompose_torch(phi, zDecomposeMat):
    # phi: (B,1,N,N)
    # zDecomposeMat: (nModes, N*N)
    phi_flat = phi.flatten(1)                  # (B, N*N)
    return phi_flat @ zDecomposeMat.T          # (B, nModes)

def zernike_compose_torch(zernike_phi_vector, zComposeMat):
    # zernike_phi_vector: (B, nModes)
    # zComposeMat: (N, N, nModes)
    B = zernike_phi_vector.shape[0]
    N = zComposeMat.shape[0]

    zComposeFlat = zComposeMat.reshape(-1, zComposeMat.shape[-1])   # (N*N, nModes)
    phi_flat = zernike_phi_vector @ zComposeFlat.T                  # (B, N*N)
    return phi_flat.reshape(B, 1, N, N)                             # (B,1,N,N)

# zernike fourier filter wfs class 

import torch
import torch.nn as nn

class zernike_fourier_filter(nn.Module):
    def __init__(
        self,
        telescope_resolution = 128,
        telescope_diameter=3.0,
        telescope_samp = 2,
        filter_ratio = 1.0,
        n_zernike_filter=13,
        z_amplitude_filter = [0,0,-6.6173,0,0,0,0,0,0,0.7833,0,0,1.0787],
        update_zernike_vector=False,
        crop_mode = "pupils",
        output_resolution = 128,
        crop_pos_noise = 0,
        crop_size_noise = 0,
        offset = 0,
        precision= None,
        device="cpu"
    ):
        super().__init__()

        # propagation, crop and resize of the intensity class
        self.precision = precision
        self.device = device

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
        self.z_amplitude_filter = z_amplitude_filter
        
        self.n_zernike_filter = n_zernike_filter
        self.update_zernike_vector = update_zernike_vector

        self.filter_pupil = circular_pupil(self.filter_resolution, device=device, dtype=precision.real)
        self.telescope_pupil = circular_pupil(self.telescope_resolution, device=device, dtype=precision.real)

        self.zDecomposeMat, self.zComposeMat = get_zernike( # zernike compose and decompose matrices for filter generation.
            pupil=self.filter_pupil.squeeze().cpu(),
            diameter=self.telescope_diameter,
            nModes=self.n_zernike_filter,
            type="torch",
        )
        self.zDecomposeMat,self.zComposeMat = self.zDecomposeMat.to(precision.real).to(device=device), self.zComposeMat.to(precision.real).to(device=device)

        self.zernike_vector = torch.zeros((self.n_zernike_filter,), dtype=precision.real, device=device)
        zAmplitude_tensor = torch.tensor(self.z_amplitude_filter, dtype=precision.real, device=device)
        self.zernike_vector[:len(zAmplitude_tensor)] += zAmplitude_tensor

        if update_zernike_vector:
            self.ZERNIKE_VECTOR = nn.Parameter(self.zernike_vector.clone())
        else:
            self.ZERNIKE_VECTOR = self.zernike_vector
        self.create_mask()
        self.piston_wfs = self.propagate(pupil=self.telescope_pupil, phi = self.telescope_pupil)

    def create_mask(self):
        zvec = self.ZERNIKE_VECTOR
        self.mask = self.zComposeMat @ zvec
        self.mask_phasor = (
            self.filter_pupil * torch.exp(1j * self.mask).unsqueeze(0).unsqueeze(0)
        ).to(device=self.device)
        self.mask_phasor = pad2size(self.mask_phasor, out_hw=(self.filter_resolution_total,self.filter_resolution_total))

    def propagate(self, phi, pupil,return_both = False,no_crop = False):
        """
        phi:   [B, 1, N, N]
        pupil: [1, 1, N, N] o [B, 1, N, N]
        Retorna:
        I:     [B, 1, R, R]   con R = self.resolution
        """
        
        if self.update_zernike_vector is True:
            self.create_mask()
        # Campo complejo en la pupila
        field = pupil * torch.exp(1j * phi * pupil)   # broadcasting soporta pupil [1,1,N,N]

        # Padding batch-aware
        field_pad = pad2size(field, (self.filter_resolution, self.filter_resolution))  # [B,1,R,R]

        # FFT2 sobre las dos últimas dimensiones
        psf = torch.fft.fftshift(
            torch.fft.fft2(field_pad, dim=(-2, -1)),
            dim=(-2, -1)
        )  # [B,1,R,R]
        wfs_psf = psf * self.mask_phasor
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
        crop_pos_noise = np.random.randint(-1*self.crop_pos_noise,self.crop_pos_noise)
        crop_size_noise = np.random.randint(-1*self.crop_size_noise,self.crop_size_noise)

        mid = (self.filter_resolution_total // 2) + crop_pos_noise
        offset = (self.telescope_resolution// 2) + crop_size_noise + self.offset
        return intensity[...,mid-offset:mid+offset,mid-offset:mid+offset]
    def resize_tensor(self,x: torch.Tensor, M: int, mode: str = "bilinear") -> torch.Tensor:
        return F.interpolate(x, size=(M, M), mode=mode, align_corners=False if mode in ("bilinear", "bicubic", "trilinear", "linear") else None)