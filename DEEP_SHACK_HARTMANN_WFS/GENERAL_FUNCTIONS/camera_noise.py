from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Any, List, Tuple, Optional, Union, Literal

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
AlignMode = Literal["lsb", "msb"]  # lsb=right-aligned, msb=left-aligned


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


def clamp_nonneg(x: Tensor, eps: float = 0.0) -> Tensor:
    return x.clamp_min(eps)


def randn_like_compat(x: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
    """
    Compatibilidad: algunas versiones de PyTorch NO soportan generator= en torch.randn_like.
    """
    if generator is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


# ============================================================
# A) Efectos óptico-sensor (diferenciables)
# ============================================================
def gaussian_blur2d(x: Tensor, sigma_px: float, ksize: int = 7) -> Tensor:
    """
    Blur gaussiano (defocus leve / MTF / smoothing). Diferenciable.
    x: (B,C,H,W)
    """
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
    k = k.repeat(C, 1, 1, 1)  # (C,1,K,K)
    return F.conv2d(x, k, padding=ksize // 2, groups=C)


def pixel_response_box(x: Tensor, ksize: int = 3) -> Tensor:
    """
    Integración espacial del píxel (pixel aperture) como box filter. Diferenciable.
    """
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
# B) Escala a electrones esperados (común en simulación)
# ============================================================
def to_expected_electrons_from_unit(
    I_unit: Tensor,
    peak_e: Union[float, Tensor],
    eps: float = 1e-12,
) -> Tensor:
    """
    Convierte intensidad "arbitraria" (I_unit >= 0) a electrones esperados λ_e.
    Método típico: normalizar por max por imagen y definir peak_e.
      λ_e = (I / max(I)) * peak_e
    """
    I = ensure_4d(I_unit)
    I = clamp_nonneg(I, 0.0)

    Imax = I.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    Irel = I / Imax

    pe = _broadcast(_as_tensor(peak_e, I), I)
    lam_e = Irel * pe
    return lam_e


# ============================================================
# C) Background/dark en electrones, y bias en DN
# ============================================================
def add_background_e(lam_e: Tensor, bg_e: Union[float, Tensor]) -> Tensor:
    """
    Suma background/dark (electrones esperados).
    """
    x = ensure_4d(lam_e)
    b = _broadcast(_as_tensor(bg_e, x), x)
    return x + b


def add_bias_dn(dn: Tensor, bias_dn: Union[float, Tensor]) -> Tensor:
    """
    Suma pedestal/black level en DN.
    """
    x = ensure_4d(dn)
    b = _broadcast(_as_tensor(bias_dn, x), x)
    return x + b


# ============================================================
# D) Fixed Pattern Noise (opcional pero común)
# ============================================================
def apply_prnu_multiplicative(x: Tensor, prnu_map: Tensor) -> Tensor:
    """
    PRNU: ganancia fija por píxel (multiplicativo).
    prnu_map: (1|B, C, H, W), valores cerca de 1.0
    """
    x = ensure_4d(x)
    if prnu_map.ndim != 4:
        raise ValueError("prnu_map debe ser (1|B, C, H, W)")
    return x * prnu_map.to(device=x.device, dtype=x.dtype)


def apply_dsnu_additive(x: Tensor, dsnu_map: Tensor) -> Tensor:
    """
    DSNU: offset fijo por píxel (aditivo).
    dsnu_map: (1|B, C, H, W)
    """
    x = ensure_4d(x)
    if dsnu_map.ndim != 4:
        raise ValueError("dsnu_map debe ser (1|B, C, H, W)")
    return x + dsnu_map.to(device=x.device, dtype=x.dtype)


# ============================================================
# E) Shot noise (REAL vs DIFF)
# ============================================================
def shot_noise_poisson(lam_e: Tensor) -> Tensor:
    """
    REAL: Poisson(λ). No diferenciable.
    """
    x = ensure_4d(lam_e)
    x = clamp_nonneg(x, 0.0)
    return torch.poisson(x)


def shot_noise_gaussian_approx(
    lam_e: Tensor,
    eps: float = 1e-6,
    generator: Optional[torch.Generator] = None
) -> Tensor:
    """
    DIFF: aproximación común del Poisson:
      y = λ + sqrt(λ) * N(0,1)
    """
    x = ensure_4d(lam_e)
    x = clamp_nonneg(x, eps)
    n = randn_like_compat(x, generator=generator)
    return x + torch.sqrt(x) * n


# ============================================================
# F) Read noise (en electrones)
# ============================================================
def read_noise_e(
    e: Tensor,
    sigma_e: Union[float, Tensor],
    generator: Optional[torch.Generator] = None
) -> Tensor:
    """
    Ruido de lectura: e + N(0, sigma_e)
    """
    x = ensure_4d(e)
    s = _broadcast(_as_tensor(sigma_e, x), x)
    n = randn_like_compat(x, generator=generator)
    return x + s * n


# ============================================================
# G) Saturación (full well)
# ============================================================
def clip_full_well_e(e: Tensor, full_well_e: Union[float, Tensor]) -> Tensor:
    """
    Clipping físico en electrones.
    Compatible con torch antiguos: evita clamp(float, Tensor).
    """
    x = ensure_4d(e)
    fw = _broadcast(_as_tensor(full_well_e, x), x)

    # clamp a [0, fw] sin mezclar float con Tensor
    x = torch.clamp_min(x, 0.0)
    x = torch.minimum(x, fw)
    return x



# ============================================================
# H) Conversión e- -> DN
# ============================================================
def electrons_to_dn(e: Tensor, gain_e_per_dn: Union[float, Tensor], eps: float = 1e-12) -> Tensor:
    """
    DN = e / gain. gain_e_per_dn = electrones por DN.
    """
    x = ensure_4d(e)
    g = _broadcast(_as_tensor(gain_e_per_dn, x), x).clamp_min(eps)
    return x / g


# ============================================================
# I) Cuantización ADC (REAL vs STE)
# ============================================================
def adc_quantize_round(dn_analog: Tensor, bits: int, clip: bool = True) -> Tensor:
    """
    REAL: round + clamp a [0, 2^bits-1]
    """
    x = ensure_4d(dn_analog)
    max_dn = float(2**bits - 1)
    y = torch.round(x)
    if clip:
        y = y.clamp(0.0, max_dn)
    return y


def round_ste(x: Tensor) -> Tensor:
    """
    STE para round:
      forward: round(x)
      backward: ~ identidad
    """
    return x + (torch.round(x) - x).detach()


def adc_quantize_ste(dn_analog: Tensor, bits: int, clip: bool = True) -> Tensor:
    """
    DIFF: cuantización con STE.
    """
    x = ensure_4d(dn_analog)
    max_dn = float(2**bits - 1)
    y = round_ste(x)
    if clip:
        y = y.clamp(0.0, max_dn)
    return y


# ============================================================
# J) Modos Mono8 / Mono12 / Mono16(cont.)
# ============================================================
def quantize_by_mode(
    dn_analog: Tensor,
    mode: Literal["Mono8", "Mono12", "Mono16"],
    *,
    use_ste: bool = False,
    align: AlignMode = "lsb",
) -> Tensor:
    """
    Aplica cuantización según modo:
    - Mono8  -> 8 bits (0..255)
    - Mono12 -> 12 bits (0..4095)
    - Mono16 -> contenedor uint16: por defecto 12 bits efectivos y alineación.
    """
    x = ensure_4d(dn_analog)

    if mode == "Mono8":
        bits = 8
    elif mode == "Mono12":
        bits = 12
    elif mode == "Mono16":
        # IMX426 ADC máx 12-bit. Mono16 suele ser contenedor.
        bits = 12
    else:
        raise ValueError("mode debe ser 'Mono8', 'Mono12' o 'Mono16'")

    q = adc_quantize_ste(x, bits) if use_ste else adc_quantize_round(x, bits)

    if mode != "Mono16":
        return q

    # Representación en 16-bit (alineación):
    if align == "lsb":
        return q  # 0..4095 dentro de uint16
    elif align == "msb":
        shift = 16 - bits  # 4
        return q * (2.0 ** shift)  # left shift (<<4)
    else:
        raise ValueError("align debe ser 'lsb' o 'msb'")


# ============================================================
# K) Pipeline modular
# ============================================================
Step = Tuple[Callable[..., Tensor], Dict[str, Any]]

@dataclass
class NoisePipeline:
    steps: List[Step]

    def __call__(self, x: Tensor) -> Tensor:
        for fn, kwargs in self.steps:
            x = fn(x, **kwargs)
        return x
