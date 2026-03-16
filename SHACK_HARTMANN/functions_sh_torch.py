import math
import torch
import torch.nn.functional as F

def split_rowmajor(x: torch.Tensor, M: int) -> torch.Tensor:
    """
    (B,1,N,N) -> (B, M*M, n, n) en orden ráster (izq→der, arriba→abajo).
    Usando unfold (robusto y perfectamente invertible con fold).
    """
    if x.ndim != 4:
        raise ValueError("x debe tener shape (B, 1, N, N).")
    B, C, N, N2 = x.shape
    if C != 1:
        raise ValueError("C debe ser 1.")
    if N != N2:
        raise ValueError("Debe ser cuadrado (N, N).")
    if N % M != 0:
        raise ValueError(f"N={N} debe ser divisible por M={M}.")

    n = N // M  # tamaño de cada subapertura

    # (B, 1, N, N) -> (B, 1*n*n, L) con L = M*M en orden ráster
    patches = F.unfold(x, kernel_size=(n, n), stride=(n, n))  # (B, n*n, M*M)

    # (B, n*n, L) -> (B, L, n, n)
    blocks = patches.transpose(1, 2).contiguous().reshape(B, M * M, n, n)
    return blocks


def merge_rowmajor(blocks: torch.Tensor, M: int) -> torch.Tensor:
    """
    Inversa exacta de split_rowmajor:
    (B, M*M, n, n) -> (B,1,N,N) en el mismo orden ráster.
    """
    if blocks.ndim != 4:
        raise ValueError("blocks debe tener shape (B, M*M, n, n).")
    B, L, n, n2 = blocks.shape
    if n != n2:
        raise ValueError("Los bloques deben ser cuadrados (n, n).")
    if L != M * M:
        raise ValueError(f"L={L} no coincide con M*M={M*M}.")

    N = M * n

    # (B, L, n, n) -> (B, n*n, L)
    patches = blocks.reshape(B, L, n * n).transpose(1, 2).contiguous()

    # fold reconstruye (B,1,N,N) con stride=n (sin overlap)
    x = F.fold(patches, output_size=(N, N), kernel_size=(n, n), stride=(n, n))
    return x  # (B,1,N,N)


def overlap_from_psf(psf: torch.Tensor, samp: int, pupil_px: int) -> torch.Tensor:
    """
    (B, L, Npad, Npad) -> (B, H, W) sumando intensidades en orden ráster.
    L = M*M (orden igual al split_rowmajor).
    Usa fold con stride = microLens_px para permitir overlap cuando samp>1.
    """
    if psf.ndim != 4:
        raise ValueError("psf debe ser (B, L, Npad, Npad).")
    B, L, Npad, Npad2 = psf.shape
    if Npad != Npad2:
        raise ValueError("Npad debe ser cuadrado.")
    if samp <= 0:
        raise ValueError("samp debe ser > 0.")

    M = int(math.isqrt(L))
    if M * M != L:
        raise ValueError(f"L={L} no es un cuadrado perfecto (M^2).")

    if pupil_px % M != 0:
        raise ValueError(f"pupil_px={pupil_px} debe ser divisible por M={M}.")

    microLens_px = pupil_px // M
    expected_Npad = microLens_px * samp
    if Npad != expected_Npad:
        raise ValueError(f"Npad={Npad} != microLens_px*samp={microLens_px}*{samp}={expected_Npad}")

    stride = microLens_px  # clave: overlap cuando samp>1

    H = (M - 1) * stride + Npad
    W = (M - 1) * stride + Npad

    # (B, L, Npad, Npad) -> (B, Npad*Npad, L)
    patches = psf.reshape(B, L, Npad * Npad).transpose(1, 2).contiguous()

    # fold coloca patches en orden ráster y suma automáticamente en solapes
    sensor = F.fold(
        patches,
        output_size=(H, W),
        kernel_size=(Npad, Npad),
        stride=(stride, stride),
    )  # (B,1,H,W)

    return sensor[:, 0]  # (B,H,W)