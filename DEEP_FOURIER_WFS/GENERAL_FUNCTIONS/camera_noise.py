from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Any, List, Tuple, Optional, Union, Literal

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
AlignMode = Literal["lsb", "msb"]


# ============================================================
# Helpers
# ============================================================
def ensure_4d(x: Tensor) -> Tensor:
    if x.ndim != 4:
        raise ValueError(f"Se esperaba (B,C,H,W). Llegó: {tuple(x.shape)}")
    return x


def _as_tensor(v: Union[float, Tensor], like: Tensor) -> Tensor:
    if torch.is_tensor(v):
        return v.to(device=like.device, dtype=like.dtype)
    return torch.tensor(v, device=like.device, dtype=like.dtype)


def _broadcast(p: Tensor, x: Tensor) -> Tensor:
    while p.ndim < x.ndim:
        p = p.unsqueeze(-1)
    return p


def clamp_nonneg_soft(x: Tensor, beta: float = 20.0) -> Tensor:
    """
    ReLU suave: aproxima max(x, 0) de forma derivable.
    """
    return F.softplus(beta * x) / beta


def randn_like_compat(x: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
    if generator is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def rand_like_uniform(x: Tensor, low: float = -0.5, high: float = 0.5,
                      generator: Optional[torch.Generator] = None) -> Tensor:
    if generator is None:
        u = torch.rand_like(x)
    else:
        u = torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return low + (high - low) * u


# ============================================================
# A) Efectos óptico-sensor (diferenciables)
# ============================================================
def gaussian_blur2d(x: Tensor, sigma_px: float, ksize: int = 7) -> Tensor:
    x = ensure_4d(x)
    if sigma_px <= 0:
        return x
    if ksize % 2 == 0:
        ksize += 1

    device, dtype = x.device, x.dtype
    ax = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx**2 + yy**2) / (2 * sigma_px**2))
    k = (k / k.sum()).view(1, 1, ksize, ksize)

    C = x.shape[1]
    k = k.repeat(C, 1, 1, 1)
    return F.conv2d(x, k, padding=ksize // 2, groups=C)


def pixel_response_box(x: Tensor, ksize: int = 3) -> Tensor:
    x = ensure_4d(x)
    if ksize <= 1:
        return x

    device, dtype = x.device, x.dtype
    k = torch.ones((1, 1, ksize, ksize), device=device, dtype=dtype)
    k = (k / k.sum()).view(1, 1, ksize, ksize)

    C = x.shape[1]
    k = k.repeat(C, 1, 1, 1)
    return F.conv2d(x, k, padding=ksize // 2, groups=C)


# ============================================================
# B) Escala a electrones esperados (versiones differentiable-friendly)
# ============================================================
def to_expected_electrons_from_unit(
    I_unit: Tensor,
    peak_e: Union[float, Tensor],
    eps: float = 1e-12,
) -> Tensor:
    """
    Versión original: normaliza por max por imagen.
    Derivable, pero puede hacer raro el gradiente del DOE.
    """
    I = ensure_4d(I_unit)
    I = clamp_nonneg_soft(I)

    Imax = I.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    Irel = I / Imax

    pe = _broadcast(_as_tensor(peak_e, I), I)
    return Irel * pe


def to_expected_electrons_softmaxnorm(
    I_unit: Tensor,
    peak_e: Union[float, Tensor],
    alpha: float = 20.0,
    eps: float = 1e-12,
) -> Tensor:
    """
    Aproxima el max con log-sum-exp para repartir mejor el gradiente.
    alpha alto -> más parecido a max real.
    """
    I = ensure_4d(I_unit)
    I = clamp_nonneg_soft(I)

    B, C, H, W = I.shape
    z = I.view(B, C, -1)

    soft_max = torch.logsumexp(alpha * z, dim=-1, keepdim=True) / alpha
    soft_max = soft_max.view(B, C, 1, 1).clamp_min(eps)

    Irel = I / soft_max
    pe = _broadcast(_as_tensor(peak_e, I), I)
    return Irel * pe


def to_expected_electrons_linear(
    I_unit: Tensor,
    scale_e: Union[float, Tensor],
) -> Tensor:
    """
    Escala absoluta: mejor si quieres física más real y gradiente más estable.
    """
    I = ensure_4d(I_unit)
    I = clamp_nonneg_soft(I)
    s = _broadcast(_as_tensor(scale_e, I), I)
    return I * s


# ============================================================
# C) Background / bias
# ============================================================
def add_background_e(lam_e: Tensor, bg_e: Union[float, Tensor]) -> Tensor:
    x = ensure_4d(lam_e)
    b = _broadcast(_as_tensor(bg_e, x), x)
    return x + b


def add_bias_dn(dn: Tensor, bias_dn: Union[float, Tensor]) -> Tensor:
    x = ensure_4d(dn)
    b = _broadcast(_as_tensor(bias_dn, x), x)
    return x + b


# ============================================================
# D) Shot noise differentiable
# ============================================================
def shot_noise_gaussian_approx(
    lam_e: Tensor,
    eps: float = 1e-6,
    generator: Optional[torch.Generator] = None
) -> Tensor:
    """
    Aproximación diferenciable clásica del Poisson:
      y = λ + sqrt(λ) * N(0,1)
    """
    x = ensure_4d(lam_e)
    x = clamp_nonneg_soft(x) + eps
    n = randn_like_compat(x, generator=generator)
    return x + torch.sqrt(x) * n


def shot_noise_anscombe_approx(
    lam_e: Tensor,
    eps: float = 1e-6,
    generator: Optional[torch.Generator] = None
) -> Tensor:
    """
    Variante estabilizada por varianza, útil en bajo flujo.
    No es Poisson exacto, pero puede ser más estable.
    """
    x = ensure_4d(lam_e)
    x = clamp_nonneg_soft(x) + eps
    n = randn_like_compat(x, generator=generator)
    return x + torch.sqrt(x + 3.0 / 8.0) * n


# ============================================================
# E) Read noise
# ============================================================
def read_noise_e(
    e: Tensor,
    sigma_e: Union[float, Tensor],
    generator: Optional[torch.Generator] = None
) -> Tensor:
    x = ensure_4d(e)
    s = _broadcast(_as_tensor(sigma_e, x), x)
    n = randn_like_compat(x, generator=generator)
    return x + s * n


# ============================================================
# F) Saturación suave
# ============================================================
def soft_clip_full_well_e(
    e: Tensor,
    full_well_e: Union[float, Tensor],
    eps: float = 1e-12,
) -> Tensor:
    """
    Saturación suave:
      y = fw * (1 - exp(-x/fw))
    - lineal cerca de 0
    - satura suave a fw
    - totalmente derivable
    """
    x = ensure_4d(e)
    x = clamp_nonneg_soft(x)
    fw = _broadcast(_as_tensor(full_well_e, x), x).clamp_min(eps)
    return fw * (1.0 - torch.exp(-x / fw))


def hard_clip_full_well_e(e: Tensor, full_well_e: Union[float, Tensor]) -> Tensor:
    """
    Por si quieres comparar contra la versión dura.
    """
    x = ensure_4d(e)
    fw = _broadcast(_as_tensor(full_well_e, x), x)
    x = torch.clamp_min(x, 0.0)
    x = torch.minimum(x, fw)
    return x


# ============================================================
# G) e- -> DN
# ============================================================
def electrons_to_dn(e: Tensor, gain_e_per_dn: Union[float, Tensor], eps: float = 1e-12) -> Tensor:
    x = ensure_4d(e)
    g = _broadcast(_as_tensor(gain_e_per_dn, x), x).clamp_min(eps)
    return x / g


# ============================================================
# H) Quantization differentiable
# ============================================================
def round_ste(x: Tensor) -> Tensor:
    return x + (torch.round(x) - x).detach()


def adc_quantize_ste(dn_analog: Tensor, bits: int, clip: bool = True) -> Tensor:
    x = ensure_4d(dn_analog)
    max_dn = float(2**bits - 1)
    y = round_ste(x)
    if clip:
        y = y.clamp(0.0, max_dn)
    return y


def adc_quantize_uniform_noise(
    dn_analog: Tensor,
    bits: int,
    clip: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """
    Aproximación continua a cuantización:
    suma ruido uniforme de +/- 0.5 LSB.
    """
    x = ensure_4d(dn_analog)
    max_dn = float(2**bits - 1)

    y = x + rand_like_uniform(x, -0.5, 0.5, generator=generator)
    if clip:
        y = y.clamp(0.0, max_dn)
    return y


def quantize_by_mode_diff(
    dn_analog: Tensor,
    mode: Literal["Mono8", "Mono12", "Mono16"],
    *,
    method: Literal["ste", "uniform"] = "ste",
    align: AlignMode = "lsb",
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    x = ensure_4d(dn_analog)

    if mode == "Mono8":
        bits = 8
    elif mode == "Mono12":
        bits = 12
    elif mode == "Mono16":
        bits = 12
    else:
        raise ValueError("mode debe ser 'Mono8', 'Mono12' o 'Mono16'")

    if method == "ste":
        q = adc_quantize_ste(x, bits, clip=True)
    elif method == "uniform":
        q = adc_quantize_uniform_noise(x, bits, clip=True, generator=generator)
    else:
        raise ValueError("method debe ser 'ste' o 'uniform'")

    if mode != "Mono16":
        return q

    if align == "lsb":
        return q
    elif align == "msb":
        shift = 16 - bits
        return q * (2.0 ** shift)
    else:
        raise ValueError("align debe ser 'lsb' o 'msb'")


# ============================================================
# I) Pipeline
# ============================================================
Step = Tuple[Callable[..., Tensor], Dict[str, Any]]

@dataclass
class NoisePipeline:
    steps: List[Step]

    def __call__(self, x: Tensor) -> Tensor:
        for fn, kwargs in self.steps:
            x = fn(x, **kwargs)
        return x