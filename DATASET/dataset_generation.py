import torch
import numpy as np
from DATASET.Zernike import *
from DATASET.vonkarman_generator import VonKarmanPhaseScreenGenerator
from GENERAL_FUNCTIONS.functions_torch import * 
import os, json, csv
import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------------------------
# Zernike helpers (robustos)
# ---------------------------

def _as_decompose_2d(D: torch.Tensor, N: int, nModes: int) -> torch.Tensor:
    """
    Devuelve D en forma 2D para decompose:
      - (nModes, P)  o  (P, nModes)
    Acepta también:
      - (nModes, N, N) o (N, N, nModes)
    """
    P = N * N
    if D.ndim == 2:
        return D
    if D.ndim == 3:
        if D.shape == (nModes, N, N):
            return D.reshape(nModes, P)          # (nModes, P)
        if D.shape == (N, N, nModes):
            return D.reshape(P, nModes)          # (P, nModes)
    raise ValueError(f"zDecomposeMat shape no soportado: {tuple(D.shape)}")

def _as_compose_2d(C: torch.Tensor, N: int, nModes: int) -> torch.Tensor:
    """
    Devuelve C en forma 2D para compose:
      - (P, nModes) o (nModes, P)
    Acepta también:
      - (N, N, nModes) o (nModes, N, N)
    """
    P = N * N
    if C.ndim == 2:
        return C
    if C.ndim == 3:
        if C.shape == (N, N, nModes):
            return C.reshape(P, nModes)          # (P, nModes)
        if C.shape == (nModes, N, N):
            return C.reshape(nModes, P)          # (nModes, P)
    raise ValueError(f"zComposeMat shape no soportado: {tuple(C.shape)}")

def zernike_decompose_batch(phi: torch.Tensor, zDecomposeMat: torch.Tensor) -> torch.Tensor:
    """
    phi: [B,1,N,N]
    return: [B,nModes]
    """
    assert phi.ndim == 4 and phi.shape[1] == 1, f"phi debe ser [B,1,N,N], llegó {phi.shape}"
    B, _, N, N2 = phi.shape
    assert N == N2
    P = N * N

    # aplanar
    x = phi.reshape(B, P)  # [B,P]

    # normalizar forma de D
    # nModes lo inferimos desde D
    nModes = zDecomposeMat.shape[0] if (zDecomposeMat.ndim == 2 and zDecomposeMat.shape[0] != P) else \
             zDecomposeMat.shape[-1] if zDecomposeMat.ndim == 3 else \
             zDecomposeMat.shape[1]
    D2 = _as_decompose_2d(zDecomposeMat, N=N, nModes=nModes).to(device=phi.device, dtype=phi.dtype)

    if D2.shape[1] == P:          # (nModes, P)
        return x @ D2.T           # [B,nModes]
    elif D2.shape[0] == P:        # (P, nModes)
        return x @ D2             # [B,nModes]
    else:
        raise ValueError(f"zDecomposeMat 2D incompatible: {tuple(D2.shape)} con P={P}")

def zernike_compose_batch(coefs: torch.Tensor, zComposeMat: torch.Tensor, N: int) -> torch.Tensor:
    """
    coefs: [B,nModes]
    return: [B,1,N,N]
    """
    assert coefs.ndim == 2, f"coefs debe ser [B,nModes], llegó {coefs.shape}"
    B, nModes = coefs.shape
    P = N * N

    C2 = _as_compose_2d(zComposeMat, N=N, nModes=nModes).to(device=coefs.device, dtype=coefs.dtype)

    if C2.shape == (P, nModes):
        phi_flat = coefs @ C2.T   # [B,P]
    elif C2.shape == (nModes, P):
        phi_flat = coefs @ C2     # [B,P]
    else:
        raise ValueError(f"zComposeMat 2D incompatible: {tuple(C2.shape)} con (P,nModes)=({P},{nModes})")

    return phi_flat.reshape(B, 1, N, N)

# ---------------------------
# Teoría (curvas "ideales")
# ---------------------------

def kolmogorov_rms_noll(dr0: torch.Tensor) -> torch.Tensor:
    """
    Noll/Wilson: sigma^2 ~= 1.0299 (D/r0)^(5/3)  =>  sigma = sqrt(1.0299)*dr0^(5/6)
    """
    return torch.sqrt(torch.tensor(1.0299, dtype=dr0.dtype, device=dr0.device)) * dr0.pow(5/6)

def vonkarman_rms_psd_integral(
    dr0: torch.Tensor,
    *,
    diameter: float,
    L0: float,
    pupil: torch.Tensor,
    dx: float,
    dtype=torch.float64,
    device="cpu",
) -> torch.Tensor:
    """
    Calcula sigma(phi) (piston-removida) integrando PSD vK en una grilla discreta:
      Cphi(f)=0.023 r0^(-5/3) (f^2 + 1/L0^2)^(-11/6)

    Usa filtro piston discreto:
      F(f) = 1 - |P~(f)|^2 / |P~(0)|^2
    y suma: sigma^2 ~= sum Cphi(f)*F(f)*df^2
    """
    # todo en CPU/doble para estabilidad
    pupil = pupil.to(device=device, dtype=dtype)
    N = pupil.shape[0]
    assert pupil.shape[0] == pupil.shape[1]

    # FFT del pupil
    Ptilde = torch.fft.fft2(pupil)
    A0 = torch.abs(Ptilde[0, 0])**2
    filt = 1.0 - (torch.abs(Ptilde)**2) / (A0 + 1e-30)
    filt = torch.clamp(filt, min=0.0)

    # grilla de frecuencias (cycles/m)
    fx = torch.fft.fftfreq(N, d=dx).to(device=device, dtype=dtype)
    fy = torch.fft.fftfreq(N, d=dx).to(device=device, dtype=dtype)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    f2 = FX**2 + FY**2

    df = 1.0 / (N * dx)
    dA_f = (df**2)

    # r0 desde dr0
    r0 = (torch.tensor(diameter, dtype=dtype, device=device) / dr0.to(dtype=dtype, device=device)).clamp(min=1e-12)

    # PSD base (sin r0)
    invL0_2 = (1.0 / torch.tensor(L0, dtype=dtype, device=device))**2
    base = (f2 + invL0_2).pow(-11/6)

    # constante 0.023
    C0 = torch.tensor(0.023, dtype=dtype, device=device)

    # integrar por cada r0: sigma^2 = 0.023*r0^(-5/3)*sum(base*filt)*df^2
    integ = torch.sum(base * filt) * dA_f
    sigma2 = C0 * r0.pow(-5/3) * integ
    sigma = torch.sqrt(torch.clamp(sigma2, min=0.0))

    return sigma.to(dr0.device, dr0.dtype)

# ---------------------------
# Preview figure
# ---------------------------

def _save_last_preview(phi_last_1: torch.Tensor, z_last_1: torch.Tensor, zComposeMat: torch.Tensor, out_path: str):
    """
    phi_last_1: [1,1,N,N] en torch
    z_last_1:   [1,nModes]
    """
    with torch.no_grad():
        N = phi_last_1.shape[-1]
        phi_rec = zernike_compose_batch(z_last_1, zComposeMat, N=N)  # [1,1,N,N]
        resid = phi_last_1 - phi_rec

        # CPU para plot
        a = phi_last_1[0,0].detach().cpu()
        b = phi_rec[0,0].detach().cpu()
        c = resid[0,0].detach().cpu()

        m = float(a.abs().max().clamp(min=1e-12))  # "máximo del primero" (abs para escala simétrica)

        fig, axs = plt.subplots(1, 3, figsize=(12, 4), dpi=140)
        im0 = axs[0].imshow(a, vmin=-m, vmax=m); axs[0].set_title("phi (última)"); axs[0].axis("off")
        im1 = axs[1].imshow(b, vmin=-m, vmax=m); axs[1].set_title("phi_rec (Zernike)"); axs[1].axis("off")
        im2 = axs[2].imshow(c, vmin=-m, vmax=m); axs[2].set_title("residual (phi-phi_rec)"); axs[2].axis("off")
        plt.tight_layout()
        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

# ---------------------------
# Dataset generator (REHECHO)
# ---------------------------

def generate_atmosphere_dataset(
    out_dir: str,
    *,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.float32,

    nModes: int = 68,
    dr0_range: tuple[float, float] = (10.0, 100.0),  # dr0 = D/r0
    diameter: float = 3.0,

    nSamples: int = 10000,
    nRes: int = 128,

    l0: float = 0.001,
    L0: float = 25.0,

    min_batch: int = 100,       # tu restricción
    part_size: int = 5000,      # shards (puede NO dividir nSamples; último shard parcial)
    seed: int | None = 1234,

    save_on_cpu: bool = True,
    preview_name: str = "preview_last.png",

    stats_name_pt: str = "r0_stats.pt",
    stats_name_csv: str = "r0_stats.csv",
    plot_vs_dr0: str = "r0_stats_vs_dr0.png",
    plot_vs_r0: str = "r0_stats_vs_r0.png",
):
    """
    Guarda shards:
      - atm_partXXXX.pt : dict con
          phi     [part,1,nRes,nRes]
          zernike [part,nModes]
          r0      [part]
          dr0     [part]

    Ahora:
      - Funciona para cualquier nSamples múltiplo de min_batch
      - part_size NO necesita dividir nSamples (último shard parcial)
      - dr0_vec usa steps = min(100, total_batches) para evitar bins vacíos
    """

    # checks mínimos (solo lo necesario)
    assert nSamples % min_batch == 0, f"nSamples debe ser múltiplo de {min_batch}"
    assert part_size % min_batch == 0, f"part_size debe ser múltiplo de {min_batch}"
    assert nSamples > 0, "nSamples debe ser > 0"

    os.makedirs(out_dir, exist_ok=True)

    # seeds
    if seed is not None:
        torch.manual_seed(seed)
        if "cuda" in str(device):
            torch.cuda.manual_seed_all(seed)

    # pupil + zernike mats
    telescope_pupil = circular_pupil(nRes, device=device).to(dtype=dtype)  # [N,N]
    zDecomposeMat_np, zComposeMat_np = get_zernike(
        pupil=telescope_pupil.detach().cpu(),
        diameter=diameter,
        nModes=nModes,
    )
    zDecomposeMat = torch.from_numpy(zDecomposeMat_np).to(device=device, dtype=dtype)
    zComposeMat   = torch.from_numpy(zComposeMat_np).to(device=device, dtype=dtype)

    # generator
    vk_atm = VonKarmanPhaseScreenGenerator(
        nRes, diameter, L0=L0, l0=l0, batch_size=min_batch
    )

    # batches totales
    total_batches = nSamples // min_batch

    # IMPORTANT: no forzar 100 dr0 si no alcanzan batches
    n_dr0 = min(100, total_batches)
    dr0_vec = torch.linspace(dr0_range[0], dr0_range[1], steps=n_dr0, device=device, dtype=dtype)
    r0_vec  = (torch.tensor(diameter, device=device, dtype=dtype) / dr0_vec)  # [n_dr0]

    # schedule de batches por dr0: lo más parejo posible
    # base batches por dr0 y un resto distribuido al inicio
    base = total_batches // n_dr0
    rem  = total_batches % n_dr0
    batches_per_dr0 = torch.full((n_dr0,), base, device=device, dtype=torch.int64)
    if rem > 0:
        batches_per_dr0[:rem] += 1  # primeros rem dr0 reciben 1 batch extra

    # stats buffers (por dr0)
    pupil_mask = (telescope_pupil > 0.5)  # bool [N,N]
    stats_sum   = torch.zeros(n_dr0, device=device, dtype=torch.float64)
    stats_sumsq = torch.zeros(n_dr0, device=device, dtype=torch.float64)
    stats_count = torch.zeros(n_dr0, device=device, dtype=torch.int64)

    # metadata
    meta = {
        "out_dir": out_dir,
        "device": str(device),
        "dtype": str(dtype),
        "nModes": int(nModes),
        "diameter": float(diameter),
        "nRes": int(nRes),
        "nSamples": int(nSamples),
        "part_size": int(part_size),
        "min_batch": int(min_batch),
        "L0": float(L0),
        "l0": float(l0),
        "dr0_range": [float(dr0_range[0]), float(dr0_range[1])],
        "dr0_vec_len": int(n_dr0),
        "total_batches": int(total_batches),
        "batches_per_dr0": batches_per_dr0.detach().cpu().tolist(),
        "seed": None if seed is None else int(seed),
        "save_on_cpu": bool(save_on_cpu),
        "files": [],
        "preview": preview_name,
        "stats_pt": stats_name_pt,
        "stats_csv": stats_name_csv,
        "plots": [plot_vs_dr0, plot_vs_r0],
        "theory": {
            "kolmogorov_noll_sigma2": "1.0299*(D/r0)^(5/3)",
            "vonkarman_psd": "0.023*r0^(-5/3)*(f^2+1/L0^2)^(-11/6) integrated with piston filter",
        },
    }
    meta_path = os.path.join(out_dir, "meta.txt")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=2, ensure_ascii=False))

    # helper para crear buffers del shard (permite último shard parcial)
    def _alloc_part_buffers(cur_part_size: int):
        part_phi = torch.empty((cur_part_size, 1, nRes, nRes), device=device, dtype=dtype)
        part_z   = torch.empty((cur_part_size, nModes), device=device, dtype=dtype)
        part_r0  = torch.empty((cur_part_size,), device=device, dtype=dtype)
        part_dr0 = torch.empty((cur_part_size,), device=device, dtype=dtype)
        return part_phi, part_z, part_r0, part_dr0

    # preview
    last_phi_1 = None
    last_z_1 = None

    global_sample_idx = 0
    part_idx = 0

    # inicializar primer shard
    remaining = nSamples - global_sample_idx
    cur_part_size = min(part_size, remaining)
    batches_in_part = cur_part_size // min_batch
    b_in_part = 0

    part_phi, part_z, part_r0, part_dr0 = _alloc_part_buffers(cur_part_size)

    # loop por dr0 y batches asignados
    for i in range(n_dr0):
        r0_i = float(r0_vec[i].item())
        dr0_i = float(dr0_vec[i].item())

        vk_atm.update_parameters(r0=r0_i)

        for _ in range(int(batches_per_dr0[i].item())):
            # generar batch
            batch_phi = vk_atm.generate_total_phase().to(device=device, dtype=dtype)  # [B,1,N,N]
            batch_z = zernike_decompose_batch(batch_phi, zDecomposeMat)              # [B,nModes]

            # stats: std dentro de pupila por sample
            vals = batch_phi[:, 0, :, :][:, pupil_mask]  # [B, nPixInPupil]
            std_each = torch.std(vals, dim=1, unbiased=False).to(torch.float64)  # [B]
            stats_sum[i]   += std_each.sum()
            stats_sumsq[i] += (std_each**2).sum()
            stats_count[i] += std_each.numel()

            # copiar a shard
            i0 = b_in_part * min_batch
            i1 = i0 + min_batch
            part_phi[i0:i1] = batch_phi
            part_z[i0:i1]   = batch_z
            part_r0[i0:i1]  = torch.full((min_batch,), r0_i, device=device, dtype=dtype)
            part_dr0[i0:i1] = torch.full((min_batch,), dr0_i, device=device, dtype=dtype)

            # preview
            last_phi_1 = batch_phi[-1:].detach()
            last_z_1   = batch_z[-1:].detach()

            b_in_part += 1
            global_sample_idx += min_batch

            # ¿Shard lleno o dataset completo?
            if b_in_part == batches_in_part or global_sample_idx == nSamples:
                used = b_in_part * min_batch  # número real de samples en este shard

                out_path = os.path.join(out_dir, f"atm_part{part_idx:04d}.pt")
                payload = {
                    "phi":     part_phi[:used].detach().cpu() if save_on_cpu else part_phi[:used].detach(),
                    "zernike": part_z[:used].detach().cpu()   if save_on_cpu else part_z[:used].detach(),
                    "r0":      part_r0[:used].detach().cpu()  if save_on_cpu else part_r0[:used].detach(),
                    "dr0":     part_dr0[:used].detach().cpu() if save_on_cpu else part_dr0[:used].detach(),
                }
                torch.save(payload, out_path)

                meta["files"].append(os.path.basename(out_path))
                with open(meta_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(meta, indent=2, ensure_ascii=False))

                part_idx += 1
                b_in_part = 0

                # si terminamos dataset, salimos
                if global_sample_idx == nSamples:
                    break

                # crear siguiente shard (posible parcial)
                remaining = nSamples - global_sample_idx
                cur_part_size = min(part_size, remaining)
                batches_in_part = cur_part_size // min_batch
                part_phi, part_z, part_r0, part_dr0 = _alloc_part_buffers(cur_part_size)

                if "cuda" in str(device):
                    torch.cuda.empty_cache()

        if global_sample_idx == nSamples:
            break

    # preview figure
    if last_phi_1 is not None and last_z_1 is not None:
        preview_path = os.path.join(out_dir, preview_name)
        _save_last_preview(last_phi_1, last_z_1, zComposeMat, preview_path)

    # ---------------------------
    # stats finales + teoría + plots
    # ---------------------------
    count = stats_count.clamp(min=1).to(torch.float64)
    mean_std = (stats_sum / count).to(dtype)
    var_std  = (stats_sumsq / count) - (mean_std.to(torch.float64)**2)
    var_std  = torch.clamp(var_std, min=0.0).to(dtype)
    std_of_std = torch.sqrt(var_std)

    theo_kolm = kolmogorov_rms_noll(dr0_vec)

    dx = float(diameter / nRes)
    theo_vk = vonkarman_rms_psd_integral(
        dr0_vec.detach().cpu().to(torch.float64),
        diameter=diameter,
        L0=L0,
        pupil=telescope_pupil.detach().cpu(),
        dx=dx,
        dtype=torch.float64,
        device="cpu",
    ).to(device=device, dtype=dtype)

    stats = {
        "dr0": dr0_vec.detach().cpu(),
        "r0":  r0_vec.detach().cpu(),
        "mean_std_phi_in_pupil": mean_std.detach().cpu(),
        "std_of_std_phi_in_pupil": std_of_std.detach().cpu(),
        "theory_kolmogorov_noll_rms": theo_kolm.detach().cpu(),
        "theory_vonkarman_psd_rms": theo_vk.detach().cpu(),
        "batches_per_dr0": batches_per_dr0.detach().cpu(),
        "samples_per_dr0": (batches_per_dr0 * min_batch).detach().cpu(),
    }

    stats_pt_path = os.path.join(out_dir, stats_name_pt)
    torch.save(stats, stats_pt_path)

    stats_csv_path = os.path.join(out_dir, stats_name_csv)
    with open(stats_csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dr0", "r0", "mean_std_phi_in_pupil", "std_of_std_phi_in_pupil",
                    "theory_kolmogorov_noll_rms", "theory_vonkarman_psd_rms", "samples_per_dr0"])
        samples_per = (batches_per_dr0 * min_batch).detach().cpu()
        for j in range(n_dr0):
            w.writerow([
                float(stats["dr0"][j]),
                float(stats["r0"][j]),
                float(stats["mean_std_phi_in_pupil"][j]),
                float(stats["std_of_std_phi_in_pupil"][j]),
                float(stats["theory_kolmogorov_noll_rms"][j]),
                float(stats["theory_vonkarman_psd_rms"][j]),
                int(samples_per[j]),
            ])

    def _plot(x, y, yerr, yk, yvk, xlabel, outname):
        x = x.detach().cpu().numpy()
        y = y.detach().cpu().numpy()
        yerr = yerr.detach().cpu().numpy()
        yk = yk.detach().cpu().numpy()
        yvk = yvk.detach().cpu().numpy()

        plt.figure(figsize=(7, 4), dpi=140)
        plt.errorbar(x, y, yerr=yerr, fmt="o", ms=3, capsize=2, label="dataset: mean±std (std(phi) en pupila)")
        plt.plot(x, yk, "-", label="ideal Kolmogorov (Noll)")
        plt.plot(x, yvk, "-", label="ideal von Kármán (PSD integral)")
        plt.xlabel(xlabel)
        plt.ylabel("RMS fase (std dentro de pupila) [rad]")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, outname), bbox_inches="tight")
        plt.close()

    _plot(dr0_vec, mean_std, std_of_std, theo_kolm, theo_vk, "dr0 = D/r0", plot_vs_dr0)
    _plot(r0_vec,  mean_std, std_of_std, theo_kolm, theo_vk, "r0 [m]",     plot_vs_r0)

    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(meta, indent=2, ensure_ascii=False))

    return meta
