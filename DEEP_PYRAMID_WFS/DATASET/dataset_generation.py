from typing import Optional, Union, Dict, Any
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import torch
import json
import math
import time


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

    cx = (n - 1) / 2.0
    cy = (n - 1) / 2.0
    radius_px = min(cx, cy, (n - 1 - cx), (n - 1 - cy))

    y = torch.arange(n, device=device, dtype=torch.float32)
    x = torch.arange(n, device=device, dtype=torch.float32)
    X, Y = torch.meshgrid(x, y, indexing="xy")
    R = torch.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    if soft_edge_px <= 0.0:
        pupil = (R <= radius_px).to(dtype)
        return pupil

    w = float(soft_edge_px)
    pupil = torch.ones((n, n), device=device, dtype=torch.float32)
    pupil = torch.where(R >= (radius_px + w), torch.zeros_like(pupil), pupil)

    trans = (R > radius_px) & (R < (radius_px + w))
    t = (R[trans] - radius_px) / w
    pupil[trans] = 0.5 * (1.0 + torch.cos(torch.pi * t))

    return pupil.to(dtype)


def zernIndex(mode_j):
    n = int((-1. + np.sqrt(8 * (mode_j - 1) + 1)) / 2.)
    p = (mode_j - (n * (n + 1)) / 2.)
    k = n % 2
    m = int((p + k) / 2.) * 2 - k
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
    except Exception:
        import scipy
        factorial = scipy.special.factorial

    R = np.zeros(r.shape)
    for i in range(0, int((n - m) / 2) + 1):
        R += np.array(
            r ** (n - 2 * i) * (((-1) ** i) * factorial(n - i)) /
            (
                factorial(i)
                * factorial(int(0.5 * (n + m) - i))
                * factorial(int(0.5 * (n - m) - i))
            ),
            dtype="float",
        )
    return R


def get_zernike(pupil, diameter, nModes, remove_piston=1, type="numpy"):
    resolution = pupil.shape[0]
    pupilLogical = np.where(np.reshape(pupil, resolution * resolution) > 0)
    X, Y = np.where(pupil > 0)
    X = (X - (resolution + resolution % 2 - 1) / 2) / resolution * diameter
    Y = (Y - (resolution + resolution % 2 - 1) / 2) / resolution * diameter

    R = np.sqrt(X ** 2 + Y ** 2)
    R = R / R.max()
    theta = np.arctan2(Y, X)
    outFullRes = np.zeros([resolution ** 2, nModes])

    for i in range(remove_piston, nModes + remove_piston):
        n, m = zernIndex(i + 1)
        if m == 0:
            Z = np.sqrt(n + 1) * zernikeRadialFunc(n, 0, R)
        else:
            if m > 0:
                Z = np.sqrt(2 * (n + 1)) * zernikeRadialFunc(n, m, R) * np.cos(m * theta)
            else:
                m = abs(m)
                Z = np.sqrt(2 * (n + 1)) * zernikeRadialFunc(n, m, R) * np.sin(m * theta)

        if n != 0:
            Z -= Z.mean()
            Z *= (1 / np.std(Z))
        outFullRes[pupilLogical, i - remove_piston] = Z

    outFullRes = np.reshape(outFullRes, [resolution, resolution, nModes])
    zDecomposeMat = np.linalg.pinv(outFullRes.reshape(resolution ** 2, nModes))
    zComposeMat = outFullRes
    return zDecomposeMat, zComposeMat


# def zernike_decompose(phi, zDecomposeMat):
#     return zDecomposeMat@phi.reshape(-1)
# def zernike_compose(zernike_phi_vector, zComposeMat):
#     return zComposeMat@zernike_phi_vector

def zernike_decompose(phi, zDecomposeMat):
    """
    phi:           torch.Tensor de forma [nSamples, 1, N, N]
                   (también acepta [nSamples, N, N], [1, N, N] o [N, N])
    zDecomposeMat: numpy array o torch.Tensor de forma [nZernike, N*N]

    return:        torch.Tensor de forma [nSamples, nZernike]
    """
    if not torch.is_tensor(phi):
        phi = torch.as_tensor(phi)

    if phi.ndim == 2:
        phi = phi.unsqueeze(0).unsqueeze(0)
    elif phi.ndim == 3:
        phi = phi.unsqueeze(1)
    elif phi.ndim != 4:
        raise ValueError(
            f"phi debe tener forma [B,1,N,N], [B,N,N], [1,N,N] o [N,N]. Recibido: {tuple(phi.shape)}"
        )

    B, C, N, M = phi.shape
    if C != 1:
        raise ValueError(f"Se esperaba un solo canal en phi. Recibido C={C}.")
    if N != M:
        raise ValueError(f"phi debe ser cuadrada. Recibido: {N}x{M}.")

    zDecomposeMat = torch.as_tensor(zDecomposeMat, dtype=phi.dtype, device=phi.device)

    if zDecomposeMat.ndim != 2:
        raise ValueError(
            f"zDecomposeMat debe tener forma [nZernike, N*N]. Recibido: {tuple(zDecomposeMat.shape)}"
        )

    if zDecomposeMat.shape[1] != N * N:
        raise ValueError(
            f"Incompatibilidad de dimensiones: zDecomposeMat.shape[1]={zDecomposeMat.shape[1]} "
            f"pero phi tiene N*N={N * N}."
        )

    phi_flat = phi.reshape(B, N * N)
    zernike_phi_vector = phi_flat @ zDecomposeMat.T
    return zernike_phi_vector


def zernike_compose(zernike_phi_vector, zComposeMat):
    """
    zernike_phi_vector: torch.Tensor de forma [nSamples, nZernike]
                        (también acepta [nZernike])
    zComposeMat:        numpy array o torch.Tensor de forma [N, N, nZernike]
                        (también acepta [N*N, nZernike])

    return:             torch.Tensor de forma [nSamples, 1, N, N]
    """
    if not torch.is_tensor(zernike_phi_vector):
        zernike_phi_vector = torch.as_tensor(zernike_phi_vector)

    if zernike_phi_vector.ndim == 1:
        zernike_phi_vector = zernike_phi_vector.unsqueeze(0)
    elif zernike_phi_vector.ndim != 2:
        raise ValueError(
            f"zernike_phi_vector debe tener forma [B, nZernike] o [nZernike]. Recibido: {tuple(zernike_phi_vector.shape)}"
        )

    zComposeMat = torch.as_tensor(
        zComposeMat,
        dtype=zernike_phi_vector.dtype,
        device=zernike_phi_vector.device,
    )

    if zComposeMat.ndim == 3:
        N, M, nModes = zComposeMat.shape
        if N != M:
            raise ValueError(
                f"zComposeMat debe ser cuadrada en sus dos primeras dimensiones. Recibido: {tuple(zComposeMat.shape)}"
            )
        zComposeFlat = zComposeMat.reshape(N * N, nModes)
    elif zComposeMat.ndim == 2:
        N2, nModes = zComposeMat.shape
        N = int(N2 ** 0.5)
        if N * N != N2:
            raise ValueError(
                f"Si zComposeMat tiene forma [N*N, nZernike], la primera dimensión debe ser un cuadrado perfecto. Recibido: {N2}."
            )
        zComposeFlat = zComposeMat
    else:
        raise ValueError(
            f"zComposeMat debe tener forma [N,N,nZernike] o [N*N,nZernike]. Recibido: {tuple(zComposeMat.shape)}"
        )

    if zernike_phi_vector.shape[1] != nModes:
        raise ValueError(
            f"Incompatibilidad de dimensiones: zernike_phi_vector.shape[1]={zernike_phi_vector.shape[1]} "
            f"pero zComposeMat tiene nZernike={nModes}."
        )

    phi_flat = zernike_phi_vector @ zComposeFlat.T
    phi = phi_flat.reshape(-1, 1, N, N)
    return phi


# -----------------------------
# Utilities
# -----------------------------
def _resolve_device(device: Union[str, torch.device]) -> torch.device:
    dev = torch.device(device)

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"Se solicitó device='{device}', pero CUDA no está disponible.")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(
                f"Se solicitó device='{device}', pero solo hay {torch.cuda.device_count()} dispositivo(s) CUDA disponible(s)."
            )
    return dev


def _pick_default_batch(device: torch.device, resolution: int, dtype: torch.dtype, n_samples: int) -> int:
    if n_samples <= 0:
        return 1

    if device.type == "cuda":
        base = 64
        if resolution >= 512:
            base = 16
        if dtype == torch.float64:
            base = max(4, base // 4)
        return min(base, n_samples)

    base = 8
    if resolution >= 512:
        base = 4
    return min(base, n_samples)


def _sample_r0_uniform(
    n_samples: int,
    r0_min: float,
    r0_max: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: Optional[int] = None,
) -> torch.Tensor:
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if r0_min <= 0 or r0_max <= 0:
        raise ValueError("r0_min and r0_max must be > 0")
    if r0_max < r0_min:
        raise ValueError("r0_max must be >= r0_min")

    if r0_max == r0_min:
        return torch.full((n_samples,), r0_min, device=device, dtype=dtype)

    g = torch.Generator(device=device)
    if seed is None:
        g.seed()
    else:
        g.manual_seed(int(seed))

    u = torch.rand((n_samples,), generator=g, device=device, dtype=dtype)
    return r0_min + (r0_max - r0_min) * u


def _sample_exact_percentage_mask(
    n_samples: int,
    percentage: float,
    *,
    seed: Optional[int] = None,
) -> torch.Tensor:
    mask = torch.zeros(n_samples, dtype=torch.bool, device="cpu")

    if percentage <= 0.0 or n_samples <= 0:
        return mask

    if percentage >= 100.0:
        mask[:] = True
        return mask

    n_selected = int(round(n_samples * float(percentage) / 100.0))
    n_selected = max(0, min(n_selected, n_samples))

    if n_selected == 0:
        return mask

    g = torch.Generator(device="cpu")
    if seed is None:
        g.seed()
    else:
        g.manual_seed(int(seed))

    perm = torch.randperm(n_samples, generator=g)
    mask[perm[:n_selected]] = True
    return mask


def _compute_psf_from_phase(phi_2d: torch.Tensor, pupil_2d: torch.Tensor) -> torch.Tensor:
    if phi_2d.ndim != 2 or pupil_2d.ndim != 2:
        raise ValueError("phi_2d y pupil_2d deben tener forma [N,N].")
    if phi_2d.shape != pupil_2d.shape:
        raise ValueError("phi_2d y pupil_2d deben tener la misma forma.")

    work_dtype = torch.float64 if phi_2d.dtype in (torch.float64, torch.float32) else torch.float32
    phi = phi_2d.to(dtype=work_dtype)
    pupil = pupil_2d.to(dtype=work_dtype)

    complex_field = pupil * torch.exp(1j * phi)
    focal_field = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(complex_field)))
    psf = torch.abs(focal_field) ** 2
    psf = psf / torch.clamp(psf.max(), min=torch.finfo(psf.dtype).eps)
    return psf.real


def _save_phi_psf_figure(
    phi_2d: torch.Tensor,
    pupil_2d: torch.Tensor,
    save_path: Union[str, Path],
    *,
    title_prefix: str,
    phi_cmap: str = "twilight",
    psf_cmap: str = "hot",
) -> None:
    save_path = Path(save_path)

    phi_cpu = phi_2d.detach().to("cpu", dtype=torch.float32)
    pupil_cpu = pupil_2d.detach().to("cpu", dtype=torch.float32)
    psf_cpu = _compute_psf_from_phase(phi_cpu, pupil_cpu).detach().to("cpu", dtype=torch.float32)

    psf_log = torch.clamp(psf_cpu, min=1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    im0 = axes[0].imshow(phi_cpu.numpy(), cmap=phi_cmap)
    axes[0].set_title(f"{title_prefix} - phi")
    axes[0].set_xlabel("x [px]")
    axes[0].set_ylabel("y [px]")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(psf_log.numpy(), cmap=psf_cmap)
    axes[1].set_title(f"{title_prefix} - log10 PSF")
    axes[1].set_xlabel("x [px]")
    axes[1].set_ylabel("y [px]")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


# -----------------------------
# Core generator: batched r0
# -----------------------------
@torch.no_grad()
def _ft_sh_phase_screen_r0_batch_torch(
    resolution: int,
    pixel_pitch: float,
    r0_batch: torch.Tensor,
    L0: float,
    l0: float = 1e-10,
    *,
    seed_base: Optional[int] = None,
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    N = int(resolution)
    if N < 2:
        raise ValueError("resolution must be >= 2")
    if pixel_pitch <= 0:
        raise ValueError("pixel_pitch must be > 0")
    if L0 <= 0:
        raise ValueError("L0 must be > 0")
    if l0 <= 0:
        raise ValueError("l0 must be > 0")

    if r0_batch.ndim != 1:
        raise ValueError("r0_batch must be a 1D tensor of shape (B,)")
    B = int(r0_batch.shape[0])
    if B < 1:
        raise ValueError("Batch must be >= 1")

    work_dtype = torch.float64 if out_dtype == torch.float32 else out_dtype
    complex_dtype = torch.complex128 if work_dtype == torch.float64 else torch.complex64

    r0_batch = r0_batch.to(device=device, dtype=work_dtype)

    del_f = 1.0 / (N * pixel_pitch)
    fx_1d = (torch.arange(-N / 2.0, N / 2.0, device=device, dtype=work_dtype) * del_f)
    fx, fy = torch.meshgrid(fx_1d, fx_1d, indexing="xy")
    f = torch.sqrt(fx ** 2 + fy ** 2)

    fm = 5.92 / l0 / (2.0 * math.pi)
    f0 = 1.0 / L0

    PSD_base = 0.023 * torch.exp(-1.0 * (f / fm) ** 2) / ((f ** 2 + f0 ** 2) ** (11.0 / 6.0))
    PSD_base[N // 2, N // 2] = 0.0

    r0_factor = (r0_batch ** (-5.0 / 3.0)).view(B, 1, 1)
    PSD_phi = PSD_base.view(1, N, N) * r0_factor

    real = torch.empty((B, N, N), device=device, dtype=work_dtype)
    imag = torch.empty((B, N, N), device=device, dtype=work_dtype)

    for k in range(B):
        gk = torch.Generator(device=device)
        if seed_base is None:
            gk.seed()
        else:
            gk.manual_seed(int(seed_base + k))
        real[k].normal_(generator=gk)
        imag[k].normal_(generator=gk)

    cn = torch.complex(real, imag).to(complex_dtype)
    cn = cn * (torch.sqrt(PSD_phi).to(work_dtype) * del_f)

    cn_shifted = torch.fft.fftshift(cn, dim=(-2, -1))
    phs_hi = torch.fft.fft2(cn_shifted, dim=(-2, -1))
    phs_hi = torch.fft.fftshift(phs_hi, dim=(-2, -1)).real.to(work_dtype)

    D = N * pixel_pitch
    coords = (torch.arange(-N / 2.0, N / 2.0, device=device, dtype=work_dtype) * pixel_pitch)
    x, y = torch.meshgrid(coords, coords, indexing="xy")

    phs_lo = torch.zeros((B, N, N), device=device, dtype=work_dtype)

    two_pi = 2.0 * math.pi
    i_unit = torch.tensor(1j, device=device, dtype=complex_dtype)

    for p in range(1, 4):
        del_f_lo = 1.0 / ((3 ** p) * D)

        fx_3 = (torch.arange(-1, 2, device=device, dtype=work_dtype) * del_f_lo)
        fxl, fyl = torch.meshgrid(fx_3, fx_3, indexing="xy")
        fl = torch.sqrt(fxl ** 2 + fyl ** 2)

        PSD_base_lo = 0.023 * torch.exp(-1.0 * (fl / fm) ** 2) / ((fl ** 2 + f0 ** 2) ** (11.0 / 6.0))
        PSD_base_lo[1, 1] = 0.0

        PSD_phi_lo = PSD_base_lo.view(1, 3, 3) * r0_factor

        cnr = torch.empty((B, 3, 3), device=device, dtype=work_dtype)
        cni = torch.empty((B, 3, 3), device=device, dtype=work_dtype)

        for k in range(B):
            gk = torch.Generator(device=device)
            if seed_base is None:
                gk.seed()
            else:
                gk.manual_seed(int(seed_base + 1000 * p + k))
            cnr[k].normal_(generator=gk)
            cni[k].normal_(generator=gk)

        cn_lo = torch.complex(cnr, cni).to(complex_dtype)
        cn_lo = cn_lo * (torch.sqrt(PSD_phi_lo).to(work_dtype) * del_f_lo)

        SH = torch.zeros((B, N, N), device=device, dtype=complex_dtype)

        for i in range(0, 2):
            for j in range(0, 2):
                phase = two_pi * (fxl[i, j] * x + fyl[i, j] * y)
                ej = torch.exp(i_unit * phase)
                SH = SH + cn_lo[:, i, j][:, None, None] * ej[None, :, :]

        phs_lo = phs_lo + SH.real.to(work_dtype)

    phs_lo = phs_lo - phs_lo.mean(dim=(-2, -1), keepdim=True)
    phs = phs_lo + phs_hi

    return phs.to(out_dtype)


def generate_atmosphere_dataset(
    out_dir: Union[str, Path],
    *,
    n_samples: int,
    resolution: int,
    diameter: float,
    L0: float,
    l0: float = 1e-10,
    r0_min: float = 0.05,
    r0_max: float = 1.0,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
    batch_size: Optional[int] = None,
    seed_r0: Optional[int] = None,
    seed_phase: Optional[int] = None,
    nModes: Optional[int] = None,
    remove_piston: int = 1,
    pupil_soft_edge_px: float = 0.0,
    return_tensor: bool = False,
    dataset_name: str = "atmos_phase_dataset.pth",
    plot_name: str = "r0_distribution.png",
    variance_plot_name: str = "phase_variance_vs_r0.png",
    zernike_only_percentage: float = 0.0,
    normal_phi_psf_plot_name: str = "sample_atmosphere_phi_psf.png",
    zernike_phi_psf_plot_name: str = "sample_zernike_phi_psf.png",
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Crea dataset:
      X:              (n_samples, 1, resolution, resolution) en CPU
      zernike:        (n_samples, nZernike) en CPU
      r0:             (n_samples,) en CPU
      pupil:          (resolution, resolution) en CPU

    Cambios:
      - ahora se especifica diameter en vez de pixel_pitch
      - pixel_pitch se calcula internamente como diameter / resolution
      - la pupila se genera internamente con circular_pupil(...)
      - la descomposición de Zernike se calcula batch a batch usando la pupila generada
      - opcionalmente un porcentaje del dataset se reemplaza por su proyección en los nModes de Zernike
      - se guardan figuras phi+PSF para una atmósfera normal y una truncada en Zernike (si corresponde)
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if resolution < 2:
        raise ValueError("resolution must be >= 2")
    if diameter <= 0:
        raise ValueError("diameter must be > 0")
    if L0 <= 0:
        raise ValueError("L0 must be > 0")
    if l0 <= 0:
        raise ValueError("l0 must be > 0")
    if r0_min <= 0 or r0_max <= 0:
        raise ValueError("r0_min and r0_max must be > 0")
    if r0_max < r0_min:
        raise ValueError("r0_max must be >= r0_min")
    if not (0.0 <= float(zernike_only_percentage) <= 100.0):
        raise ValueError("zernike_only_percentage must be between 0 and 100")
    if zernike_only_percentage > 0.0 and nModes is None:
        raise ValueError("zernike_only_percentage > 0 requires nModes to be defined")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(device)
    pixel_pitch = float(diameter) / float(resolution)

    pupil = circular_pupil(
        resolution,
        device=device,
        dtype=dtype,
        soft_edge_px=pupil_soft_edge_px,
    )

    zernike_enabled = nModes is not None

    zDecomposeMat = None
    zComposeMat = None
    n_zernike = None

    if zernike_enabled:
        pupil_np = pupil.detach().cpu().numpy()

        zDecomposeMat_np, zComposeMat_np = get_zernike(
            pupil=pupil_np,
            diameter=diameter,
            nModes=nModes,
            remove_piston=remove_piston,
        )

        zDecomposeMat = torch.as_tensor(zDecomposeMat_np, dtype=dtype, device=device)
        zComposeMat = torch.as_tensor(zComposeMat_np, dtype=dtype, device=device)

        if zDecomposeMat.ndim != 2:
            raise ValueError(
                f"zDecomposeMat debe tener forma [nZernike, N*N]. Recibido: {tuple(zDecomposeMat.shape)}"
            )
        if zDecomposeMat.shape[1] != resolution * resolution:
            raise ValueError(
                f"Incompatibilidad: zDecomposeMat.shape[1]={zDecomposeMat.shape[1]} "
                f"pero resolution*resolution={resolution * resolution}."
            )

        n_zernike = int(zDecomposeMat.shape[0])

    r0_all = _sample_r0_uniform(
        n_samples=n_samples,
        r0_min=r0_min,
        r0_max=r0_max,
        device=device,
        dtype=dtype,
        seed=seed_r0,
    )

    if batch_size is None:
        batch_size = _pick_default_batch(device, resolution, dtype, n_samples)
    if batch_size < 1:
        batch_size = 1
    batch_size = min(batch_size, n_samples)

    zernike_only_mask_cpu = _sample_exact_percentage_mask(
        n_samples=n_samples,
        percentage=float(zernike_only_percentage),
        seed=None if seed_phase is None else int(seed_phase) + 999999,
    )

    X_cpu = torch.empty((n_samples, 1, resolution, resolution), device="cpu", dtype=dtype)
    r0_cpu = r0_all.detach().to("cpu", dtype=dtype)
    pupil_cpu = pupil.detach().to("cpu", dtype=dtype)

    if zernike_enabled:
        zernike_cpu = torch.empty((n_samples, n_zernike), device="cpu", dtype=dtype)
    else:
        zernike_cpu = None

    normal_example_phi_cpu = None
    zernike_example_phi_cpu = None

    idx = 0
    while idx < n_samples:
        b = min(batch_size, n_samples - idx)
        r0_batch = r0_all[idx:idx + b]

        seed_base = None if seed_phase is None else int(seed_phase + idx)

        phs = _ft_sh_phase_screen_r0_batch_torch(
            resolution=resolution,
            pixel_pitch=pixel_pitch,
            r0_batch=r0_batch,
            L0=L0,
            l0=l0,
            seed_base=seed_base,
            device=device,
            out_dtype=dtype,
        )

        phs = phs.unsqueeze(1)

        if zernike_enabled:
            z_batch = zernike_decompose(phs, zDecomposeMat=zDecomposeMat)

            mask_batch_cpu = zernike_only_mask_cpu[idx:idx + b]
            if mask_batch_cpu.any():
                mask_batch = mask_batch_cpu.to(device=device)
                phs_trunc = zernike_compose(z_batch[mask_batch], zComposeMat=zComposeMat)
                phs = phs.clone()
                phs[mask_batch] = phs_trunc

            z_batch = zernike_decompose(phs, zDecomposeMat=zDecomposeMat)
            zernike_cpu[idx:idx + b] = z_batch.detach().to("cpu", dtype=dtype)
        else:
            mask_batch_cpu = zernike_only_mask_cpu[idx:idx + b]

        phs_cpu = phs.detach().to("cpu", dtype=dtype)
        X_cpu[idx:idx + b] = phs_cpu

        if normal_example_phi_cpu is None:
            normal_local = torch.where(~mask_batch_cpu)[0]
            if normal_local.numel() > 0:
                normal_example_phi_cpu = phs_cpu[int(normal_local[0].item()), 0].clone()

        if zernike_example_phi_cpu is None:
            zern_local = torch.where(mask_batch_cpu)[0]
            if zern_local.numel() > 0:
                zernike_example_phi_cpu = phs_cpu[int(zern_local[0].item()), 0].clone()

        idx += b

    phase_var_cpu = X_cpu[:, 0].reshape(n_samples, -1).var(dim=1, unbiased=False)

    ideal_base = torch.clamp(r0_cpu, min=torch.finfo(r0_cpu.dtype).eps) ** (-5.0 / 3.0)

    denom = torch.sum(ideal_base * ideal_base)
    if denom > 0:
        scale = torch.sum(phase_var_cpu * ideal_base) / denom
        ideal_var_cpu = scale * ideal_base
    else:
        scale = torch.tensor(0.0, dtype=r0_cpu.dtype)
        ideal_var_cpu = torch.zeros_like(phase_var_cpu)

    rel_den = torch.clamp(ideal_var_cpu.abs(), min=torch.finfo(ideal_var_cpu.dtype).eps)
    variance_relative_error_mean = torch.mean(torch.abs(phase_var_cpu - ideal_var_cpu) / rel_den)

    meta: Dict[str, Any] = dict(
        created_unix=time.time(),
        n_samples=int(n_samples),
        resolution=int(resolution),
        diameter=float(diameter),
        pixel_pitch=float(pixel_pitch),
        L0=float(L0),
        l0=float(l0),
        r0_min=float(r0_min),
        r0_max=float(r0_max),
        r0_sampling="uniform(min,max)",
        dtype=str(dtype),
        device_used=str(device),
        batch_size=int(batch_size),
        seed_r0=seed_r0,
        seed_phase=seed_phase,
        tensor_shape=list(X_cpu.shape),
        zernike_decomposition=bool(zernike_enabled),
        n_zernike=None if n_zernike is None else int(n_zernike),
        nModes=None if nModes is None else int(nModes),
        remove_piston=int(remove_piston),
        pupil_soft_edge_px=float(pupil_soft_edge_px),
        zernike_only_percentage=float(zernike_only_percentage),
        n_zernike_only_samples=int(zernike_only_mask_cpu.sum().item()),
        n_normal_samples=int((~zernike_only_mask_cpu).sum().item()),
        variance_model="Var(phi) ∝ r0^(-5/3) (scaled fit)",
        variance_scale_fit=float(scale.item()),
        variance_relative_error_mean=float(variance_relative_error_mean.item()),
    )

    save_obj = {
        "phi": X_cpu,
        "r0": r0_cpu,
        "pupil": pupil_cpu,
        "zernike": zernike_cpu,
        "zernike_only_mask": zernike_only_mask_cpu,
        "phase_var": phase_var_cpu,
        "phase_var_ideal": ideal_var_cpu,
        "meta": meta,
    }

    dataset_path = out_dir / dataset_name
    torch.save(save_obj, dataset_path)

    plot_path = out_dir / plot_name
    r0_np = r0_cpu.numpy()

    plt.figure()
    bins = min(60, max(10, int(math.sqrt(n_samples))))
    plt.hist(r0_np, bins=bins, density=True)

    span = r0_max - r0_min
    if span > 0:
        plt.axhline(y=1.0 / span, linewidth=1.0)

    plt.xlabel("r0")
    plt.ylabel("density")
    plt.title(f"r0 distribution (uniform) (n={n_samples})")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    variance_plot_path = out_dir / variance_plot_name

    r0_var_np = r0_cpu.numpy()
    phase_var_np = phase_var_cpu.numpy()
    ideal_var_np = ideal_var_cpu.numpy()

    order = r0_var_np.argsort()

    plt.figure()
    plt.scatter(r0_var_np, phase_var_np, s=12, alpha=0.7, label="dataset variance")
    plt.plot(r0_var_np[order], ideal_var_np[order], linewidth=2.0, label="ideal ~ r0^(-5/3)", color="red")
    plt.xlabel("r0")
    plt.ylabel("phase variance")
    plt.title(f"Phase variance vs r0 (n={n_samples})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(variance_plot_path, dpi=200)
    plt.close()

    if normal_example_phi_cpu is not None:
        _save_phi_psf_figure(
            normal_example_phi_cpu,
            pupil_cpu,
            out_dir / normal_phi_psf_plot_name,
            title_prefix="Normal atmosphere sample",
        )

    if zernike_example_phi_cpu is not None:
        _save_phi_psf_figure(
            zernike_example_phi_cpu,
            pupil_cpu,
            out_dir / zernike_phi_psf_plot_name,
            title_prefix="Zernike-truncated sample",
        )

    meta_json_path = out_dir / "meta.json"
    try:
        meta_json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        pass

    if return_tensor:
        return save_obj
    return None
