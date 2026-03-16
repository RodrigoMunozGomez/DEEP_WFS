import math
import time
import random
from typing import Optional, Sequence, Union

import torch
SeedType = Optional[Union[int, Sequence[int], torch.Tensor]]

def _make_seeds(batch: int, seed: SeedType) -> list[int]:
    """
    seed:
      - None: genera seeds "random" (tipo SystemRandom/time)
      - int: seeds = seed + k
      - sequence/tensor: usa esos seeds (largo batch)
    """
    if seed is None:
        R = random.SystemRandom()
        base = int(R.random() * 100000) ^ int(time.time_ns() & 0xFFFFFFFF)
        return [base + k for k in range(batch)]

    if isinstance(seed, int):
        return [seed + k for k in range(batch)]

    if isinstance(seed, torch.Tensor):
        seed_list = seed.detach().cpu().flatten().tolist()
    else:
        seed_list = list(seed)

    if len(seed_list) != batch:
        raise ValueError(f"seed list length ({len(seed_list)}) must match batch ({batch}).")

    return [int(s) for s in seed_list]


def ft_phase_screen_torch(
    N: int,
    pixel_pitch: float,
    r0: float,
    L0: float,
    l0: float = 1e-10,
    seed: SeedType = None,
    *,
    batch: int = 1,
    device: Union[str, torch.device] = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Torch version of ft_phase_screen:
      returns: (batch, N, N) float tensor on device with dtype
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")

    device = torch.device(device)
    out_dtype = dtype
    work_dtype = torch.float64 if out_dtype == torch.float32 else out_dtype  # estabilidad numérica
    complex_dtype = torch.complex128 if work_dtype == torch.float64 else torch.complex64

    # Frequency grid
    del_f = 1.0 / (N * pixel_pitch)
    fx_1d = (torch.arange(-N/2.0, N/2.0, device=device, dtype=work_dtype) * del_f)
    fx, fy = torch.meshgrid(fx_1d, fx_1d, indexing="xy")
    f = torch.sqrt(fx**2 + fy**2)

    fm = 5.92 / l0 / (2.0 * math.pi)
    f0 = 1.0 / L0

    PSD_phi = (
        0.023 * (r0 ** (-5.0 / 3.0))
        * torch.exp(-1.0 * (f / fm) ** 2)
        / ((f**2 + f0**2) ** (11.0 / 6.0))
    )
    PSD_phi[N // 2, N // 2] = 0.0

    # Batch random complex Fourier coefficients
    seeds = _make_seeds(batch, seed)

    # Generamos real/imag por elemento del batch con Generator propio
    real = torch.empty((batch, N, N), device=device, dtype=work_dtype)
    imag = torch.empty((batch, N, N), device=device, dtype=work_dtype)
    for k, s in enumerate(seeds):
        g = torch.Generator(device=device)
        g.manual_seed(s)
        real[k].normal_(generator=g)
        imag[k].normal_(generator=g)

    cn = torch.complex(real, imag).to(complex_dtype)
    cn = cn * (torch.sqrt(PSD_phi)[None, :, :].to(work_dtype) * del_f)

    # FFT pipeline replicando numpy:
    # phs = fftshift( fft2( fftshift(cn) ) )
    cn_shifted = torch.fft.fftshift(cn, dim=(-2, -1))
    phs = torch.fft.fft2(cn_shifted, dim=(-2, -1))
    phs = torch.fft.fftshift(phs, dim=(-2, -1))

    return phs.real.to(out_dtype)


def ft_sh_phase_screen_torch(
    resolution: int,
    pixel_pitch: float,
    r0: float,
    L0: float,
    l0: float = 1e-10,
    seed: SeedType = None,
    *,
    batch: int = 1,
    device: Union[str, torch.device] = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Torch version of ft_sh_phase_screen:
      returns: (batch, resolution, resolution) float tensor
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")

    device = torch.device(device)
    out_dtype = dtype
    work_dtype = torch.float64 if out_dtype == torch.float32 else out_dtype
    complex_dtype = torch.complex128 if work_dtype == torch.float64 else torch.complex64

    N = resolution
    D = resolution * pixel_pitch

    # Para mantener coherencia con tu numpy, usamos UNA base seed para hi+lo por pantalla:
    seeds = _make_seeds(batch, seed)

    # High-frequency part: usa el mismo seed por pantalla
    phs_hi = ft_phase_screen_torch(
        N,
        pixel_pitch=pixel_pitch,
        r0=r0,
        L0=L0,
        l0=l0,
        seed=seeds,  # lista de seeds (uno por batch)
        batch=batch,
        device=device,
        dtype=out_dtype,
    ).to(work_dtype)

    # Spatial grid (x,y)
    coords = (torch.arange(-N/2.0, N/2.0, device=device, dtype=work_dtype) * pixel_pitch)
    x, y = torch.meshgrid(coords, coords, indexing="xy")

    phs_lo = torch.zeros((batch, N, N), device=device, dtype=work_dtype)

    two_pi = 2.0 * math.pi
    i_unit = torch.tensor(1j, device=device, dtype=complex_dtype)

    # Low-frequency harmonics (subharmonics)
    for p in range(1, 4):
        del_f = 1.0 / ((3**p) * D)
        fx_3 = (torch.arange(-1, 2, device=device, dtype=work_dtype) * del_f)
        fx, fy = torch.meshgrid(fx_3, fx_3, indexing="xy")
        f = torch.sqrt(fx**2 + fy**2)

        fm = 5.92 / l0 / (2.0 * math.pi)
        f0 = 1.0 / L0

        PSD_phi = (
            0.023 * (r0 ** (-5.0 / 3.0))
            * torch.exp(-1.0 * (f / fm) ** 2)
            / ((f**2 + f0**2) ** (11.0 / 6.0))
        )
        PSD_phi[1, 1] = 0.0

        # cn: (batch, 3, 3) complejo, seed-derivado para que sea reproducible y distinto por p
        cn_real = torch.empty((batch, 3, 3), device=device, dtype=work_dtype)
        cn_imag = torch.empty((batch, 3, 3), device=device, dtype=work_dtype)
        for k, s in enumerate(seeds):
            g = torch.Generator(device=device)
            # mezclamos p en la seed para que no repita hi exactamente
            g.manual_seed(int(s + 1000 * p))
            cn_real[k].normal_(generator=g)
            cn_imag[k].normal_(generator=g)

        cn = torch.complex(cn_real, cn_imag).to(complex_dtype)
        cn = cn * (torch.sqrt(PSD_phi).to(work_dtype) * del_f)  # broadcast sobre (3,3)

        SH = torch.zeros((batch, N, N), device=device, dtype=complex_dtype)

        # Replicando tu loop i,j = 0..1
        # SH += cn[i,j] * exp(1j*2*pi*(fx*x + fy*y))
        for i in range(0, 2):
            for j in range(0, 2):
                phase = two_pi * (fx[i, j] * x + fy[i, j] * y)  # (N,N)
                # exp(i*phase): (N,N) complejo
                ej = torch.exp(i_unit * phase.to(work_dtype))
                SH = SH + cn[:, i, j][:, None, None] * ej[None, :, :]

        phs_lo = phs_lo + SH.real.to(work_dtype)

    # Igual que numpy: phs_lo = phs_lo.real - mean; phs = phs_lo + phs_hi
    phs_lo = phs_lo - phs_lo.mean(dim=(-2, -1), keepdim=True)
    phs = phs_lo + phs_hi

    return phs.to(out_dtype).unsqueeze(1)