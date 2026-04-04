# 1-main.py
from __future__ import annotations

import os
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from losses import CoefLoss
from dataclasses import asdict
import matplotlib.pyplot as plt

from FOURIER_WFS.functions_pyr_torch import *
from DATASET.dataset_loader import train_val_loader
from DATASET.dataset_generation import generate_atmosphere_dataset
from GENERAL_FUNCTIONS.functions_torch import circular_pupil, get_precision,norm_I

from DATASET.Zernike import *
from NN.model_manager import ModelManager
from config import get_config, save_run_info
from FOURIER_WFS.FOURIER_WFS import fourier_wfs
from GENERAL_FUNCTIONS.camera_noise import *


def laplacian_loss_2d(phi: torch.Tensor) -> torch.Tensor:
    """
    Penaliza curvatura local alta en una fase 2D o batch [B,1,H,W].
    """
    if phi.ndim == 2:
        lap = (
            -4.0 * phi[1:-1, 1:-1]
            + phi[1:-1, :-2]
            + phi[1:-1, 2:]
            + phi[:-2, 1:-1]
            + phi[2:, 1:-1]
        )
        return (lap ** 2).mean()

    elif phi.ndim == 4:
        lap = (
            -4.0 * phi[..., 1:-1, 1:-1]
            + phi[..., 1:-1, :-2]
            + phi[..., 1:-1, 2:]
            + phi[..., :-2, 1:-1]
            + phi[..., 2:, 1:-1]
        )
        return (lap ** 2).mean()

    else:
        raise ValueError("phi debe tener shape [H,W] o [B,1,H,W].")

def save_val_last_zcoef_plot(
    stage_path: Path,
    *,
    epoch: int,
    z_true_1d: torch.Tensor,   # (M,) CPU o GPU
    z_est_1d: torch.Tensor,    # (M,) CPU o GPU
    filename: str = "val_last_zcoef.png",
):
    """
    Guarda (overwrite) un plot con dos curvas: z_true vs z_est.
    """
    stage_path.mkdir(parents=True, exist_ok=True)
    out_path = stage_path / filename

    zt = z_true_1d.detach().float().cpu().numpy()
    ze = z_est_1d.detach().float().cpu().numpy()

    plt.figure(figsize=(7, 4), dpi=160)
    plt.title(f"Val last batch | epoch {epoch}")
    plt.plot(zt, label="z_true")
    plt.plot(ze, label="z_est")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()



def _save_text(path: Path, txt: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


def _load_mode_std(mode_std_path: Path) -> torch.Tensor:
    payload = torch.load(str(mode_std_path), map_location="cpu")
    if isinstance(payload, dict) and "mode_std" in payload:
        return payload["mode_std"].to(torch.float32).contiguous()
    if torch.is_tensor(payload):
        return payload.to(torch.float32).contiguous()
    raise ValueError(f"{mode_std_path} no contiene 'mode_std'.")


def _save_curve(stage_path: Path, train_rmse, val_rmse, train_rmse_w=None, val_rmse_w=None, title="loss"):
    fig_path = stage_path / "loss_curve.png"
    plt.figure(figsize=(8, 5))
    plt.plot(train_rmse, label="train_rmse_raw")
    plt.plot(val_rmse, label="val_rmse_raw")
    if train_rmse_w is not None and val_rmse_w is not None:
        plt.plot(train_rmse_w, label="train_rmse_white")
        plt.plot(val_rmse_w, label="val_rmse_white")
    plt.xlabel("epoch")
    plt.ylabel("error")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()


def _save_debug_val_plot(stage_path: Path, phi_last, I_last, zpred_last, ztrue_last, stage_idx: int):
    fig_path = stage_path / "val_last_all.png"
    plt.figure(figsize=(14, 4))
    plt.suptitle(f"Stage {stage_idx} - Last validation sample")

    plt.subplot(1, 3, 1)
    plt.title("phi (last)")
    plt.imshow(phi_last[0, 0].numpy())
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("WFS I (last)")
    plt.imshow(I_last[0, 0].numpy())
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Zernike: pred vs true (last)")
    zp = zpred_last[0].numpy()
    zt = ztrue_last[0].numpy()
    plt.plot(zt, label="true")
    plt.plot(zp, label="pred")
    plt.xlabel("mode")
    plt.ylabel("coef")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Training script")
    parser.add_argument("--expName", default="DEBUG", type=str)
    parser.add_argument("--device", default="cuda:0", type=str)
    par = parser.parse_args()

    cfg = get_config()
    source_cfg = cfg.source
    telescope_cfg = cfg.telescope
    wfs_cfg = cfg.wfs
    model_cfg = cfg.model
    stages_cfg = cfg.stages

    cfg = get_config()

    device = par.device
    expName = par.expName
    pid = os.getpid()

    # precisión global tomada desde stage 0
    precision = get_precision(stages_cfg[0].train.precision)

    telescope_pupil = circular_pupil(
        n=telescope_cfg.resolution, device=device, dtype=precision.real
    )

    # -----------------------------
    # ZERNIKE
    # -----------------------------

    zDecomposeMat, zComposeMat = get_zernike(telescope_pupil.squeeze().cpu(), diameter = telescope_cfg.diameter, nModes=stages_cfg[0].atmosphere.n_modes,type="torch")
    zDecomposeMat, zComposeMat = zDecomposeMat.to(device=device).to(dtype=precision.real), zComposeMat.to(device=device).to(dtype=precision.real)
    # -----------------------------
    # WFS
    # -----------------------------

    WFS = fourier_wfs(
        telescope_resolution=telescope_cfg.resolution,
        telescope_diameter=telescope_cfg.diameter,
        telescope_samp = telescope_cfg.samp,
        output_resolution=model_cfg.resolution,
        crop_mode = wfs_cfg.return_type,
        crop_pos_noise = wfs_cfg.crop_pos_noise,
        crop_size_noise = wfs_cfg.crop_size_noise,
        pupil_crop_ratio = wfs_cfg.pupil_crop_ratio,
        offset = wfs_cfg.offset,
        precision = precision,
        device= device,
    )
    
    wfs_output_shape = WFS.piston_wfs.shape

    # -----------------------------
    # Noise PipeLine
    # -----------------------------

#    noise_pipe = NoisePipeline(steps=[
#        (gaussian_blur2d, {"sigma_px": 0.4, "ksize": 7}),   # leve (ajusta 0.2–0.8)
#        (pixel_response_box, {"ksize": 3}),
#
#        # Aquí tratamos "electrons" como "cuentas analógicas" en DN-units antes del ADC,
#        # porque estás comparando contra un frame uint8.
#        (to_expected_electrons_from_unit, {"peak_e": 145.0}),   # ~max 145 por sobre bg
#        (add_background_e, {"bg_e": 0.9}),                      # bg encima del bias
#
#        (shot_noise_poisson, {}),
#        (read_noise_e, {"sigma_e": 0.7}),                       # ~1 DN RMS#
#
#        (clip_full_well_e, {"full_well_e": 255.0}),
#        (electrons_to_dn, {"gain_e_per_dn": 1.0}),              # identidad en este modelo DN
#        (add_bias_dn, {"bias_dn": 7.0}),
#        (quantize_by_mode, {"mode": "Mono8", "use_ste": False}),
#    ])
    noise_pipe = NoisePipeline(steps=[
        (gaussian_blur2d, {"sigma_px": 0.4, "ksize": 7}),
        (pixel_response_box, {"ksize": 3}),
        (to_expected_electrons_softmaxnorm, {"peak_e": 145.0, "alpha": 15.0}),
        (add_background_e, {"bg_e": 0.9}),
        (shot_noise_gaussian_approx, {"eps": 1e-6}),
        (read_noise_e, {"sigma_e": 0.7}),
        (soft_clip_full_well_e, {"full_well_e": 255.0}),
        (electrons_to_dn, {"gain_e_per_dn": 1.0}),
        (add_bias_dn, {"bias_dn": 7.0}),
        (quantize_by_mode_diff, {"mode": "Mono8", "method": "ste"}),
    ])

    # -----------------------------
    # Model
    # -----------------------------
    NN = ModelManager(
        device=device,
        dtype=precision.real,
        nnModel=model_cfg.name,
        input_shape=wfs_output_shape,
        output_dim=stages_cfg[0].atmosphere.n_modes,
        wts=model_cfg.weights,
    )

    # -----------------------------
    # Experiment dir
    # -----------------------------
    experiment_path = (
        f"./TRAIN/{str(stages_cfg[0].train.precision)}/"
        f"nRes_{telescope_cfg.resolution}/"
        f"nModes_{stages_cfg[0].atmosphere.n_modes}/"
        f"{expName}/"
    

    )

    wfs_path = experiment_path + "WFS/"
    wfs_figures_path = wfs_path + "figures/"
    wfs_zernike_figures_path = wfs_path + "figures_zernike/"
    
    wfs_path = Path(wfs_path)
    wfs_figures_path = Path(wfs_figures_path)
    wfs_zernike_figures_path = Path(wfs_zernike_figures_path)
    wfs_path.mkdir(parents=True,exist_ok=True)
    wfs_figures_path.mkdir(parents=True, exist_ok= True)
    wfs_zernike_figures_path.mkdir(parents=True, exist_ok=True)

    save_run_info(cfg=cfg, out_dir=experiment_path, run_name="config")
    _save_text(Path(experiment_path+"config/") / "pid.txt", str(pid))
    
    
    save_dict = {
        "source_cfg": asdict(cfg.source),
        "telescope_cfg": asdict(cfg.telescope),
        "wfs_cfg": asdict(cfg.wfs),
        "model_cfg": asdict(cfg.model),
        "stages_cfg": [asdict(stage) for stage in cfg.stages],
    }
    torch.save(save_dict, Path(experiment_path+"config/") / "all_cfg.pt")
    torch.save(WFS, wfs_path / "WFS.pt")

    a = 5
    for n in range(12):
        z_vector = torch.zeros((1,1,stages_cfg[0].atmosphere.n_modes)).to(dtype=precision.real).to(device=device)
        z_vector[0,0,n] = a
        z_phi_p = zernike_compose_torch(z_vector,zComposeMat)
        z_phi_n = zernike_compose_torch(z_vector*-1,zComposeMat)
        Ip = WFS.propagate(pupil=telescope_pupil, phi=z_phi_p,no_crop=True)
        In = WFS.propagate(pupil=telescope_pupil, phi=z_phi_n,no_crop=True)
        plt.subplot(2,2,1)
        plt.imshow(z_phi_p.squeeze().cpu())
        plt.title(f"Z {n} | AMP {a}")
        plt.axis("off")
        plt.subplot(2,2,2)
        plt.imshow(Ip.detach().squeeze().cpu())
        plt.title("Pyramid Prop")
        plt.axis("off")
        plt.subplot(2,2,3)
        plt.imshow(z_phi_n.squeeze().cpu())
        plt.title(f"Z {n} | AMP {a*-1}")
        plt.axis("off")
        plt.subplot(2,2,4)
        plt.imshow(In.detach().squeeze().cpu())
        plt.title("Pyramid Prop")
        plt.axis("off")
        plt.savefig(wfs_zernike_figures_path / f"Z{int(n)}", dpi = 200, bbox_inches="tight")


    # mode_std global (stage 0) para whitening en todos los stages
    global_mode_std = None
    global_mode_std_path = None

    stage_idx = 0
    for stage_cfg in stages_cfg:
        train_cfg = stage_cfg.train
        atmosphere_cfg = stage_cfg.atmosphere
        loss_cfg = train_cfg.coef_loss  # debe existir en config

        # -----------------------------
        # Dataset path por stage
        # -----------------------------
        dataset_path = Path(
            f"./DATASET/ATMOSPHERE/{train_cfg.precision}/"
            f"D_TEL_{telescope_cfg.diameter}/"
            f"nRes_{telescope_cfg.resolution}/"
            f"Dr0_{atmosphere_cfg.dr0_range[0]}_{atmosphere_cfg.dr0_range[1]}/"
            f"Samples_{atmosphere_cfg.n_samples}/"
            f"nModes_{atmosphere_cfg.n_modes}/"
        )

        if not dataset_path.exists():
            generate_atmosphere_dataset(
                out_dir=str(dataset_path.resolve()),
                device=device,
                dtype=precision.real,
                nModes=atmosphere_cfg.n_modes,
                r0_min=telescope_cfg.diameter/atmosphere_cfg.dr0_range[1],
                r0_max=telescope_cfg.diameter/atmosphere_cfg.dr0_range[0],
                diameter=telescope_cfg.diameter,
                n_samples=atmosphere_cfg.n_samples,
                resolution=telescope_cfg.resolution,
                l0=atmosphere_cfg.l0,
                L0=atmosphere_cfg.L0,
                zernike_only_percentage = atmosphere_cfg.zernike_only_percentage
            )

        # -----------------------------
        # Stage dir
        # -----------------------------
        stage_path = Path(experiment_path) / f"stage_{stage_idx}"
        stage_figures_path = Path(experiment_path) / f"stage_{stage_idx}/figures"
        stage_model_path = Path(experiment_path) / f"stage_{stage_idx}/wts"

        stage_path.mkdir(parents=True, exist_ok=True)
        stage_figures_path.mkdir(parents=True, exist_ok=True)
        stage_model_path.mkdir(parents=True, exist_ok=True)
        

        # -----------------------------
        # Loss setup (whitening opcional)
        # -----------------------------
        need_whiten = str(getattr(loss_cfg, "mode_norm", "raw")).lower() == "white"
        mode_std_filename = str(getattr(loss_cfg, "mode_std_filename", "mode_std.pt"))
        overwrite_mode_std = bool(getattr(loss_cfg, "overwrite_mode_std", False))
        save_mode_std_if_whiten = bool(getattr(loss_cfg, "save_mode_std_if_whiten", True))

        # -----------------------------
        # Loaders (+ mode_std solo en stage 0)
        # -----------------------------
        if stage_idx == 0:
            if need_whiten and save_mode_std_if_whiten:
                train_loader, val_loader, mode_std = train_val_loader(
                    str(dataset_path.resolve()),
                    batch_size=train_cfg.batch_size,
                    train_frac=train_cfg.train_frac,
                    dtype=precision.real,
                    compute_and_save_mode_std=True,
                    mode_std_filename=mode_std_filename,
                    overwrite_mode_std=overwrite_mode_std,
                    return_mode_std=True,
                )
                # mode_std ya es Tensor según tu loader :contentReference[oaicite:5]{index=5}
                global_mode_std = mode_std.to(device=device, dtype=precision.real)
                global_mode_std_path = dataset_path / mode_std_filename
            else:
                train_loader, val_loader = train_val_loader(
                    str(dataset_path.resolve()),
                    batch_size=train_cfg.batch_size,
                    train_frac=train_cfg.train_frac,
                    dtype=precision.real,
                )
                if need_whiten:
                    # si entrenas con weights y quieres whiten sin recomputar:
                    global_mode_std_path = dataset_path / mode_std_filename
                    global_mode_std = _load_mode_std(global_mode_std_path).to(device=device, dtype=precision.real)
        else:
            train_loader, val_loader = train_val_loader(
                str(dataset_path.resolve()),
                batch_size=train_cfg.batch_size,
                train_frac=train_cfg.train_frac,
                dtype=precision.real,
            )

        if need_whiten and global_mode_std is None:
            raise RuntimeError(
                "mode_norm='white' pero global_mode_std=None. "
                "Asegúrate de generar/cargar mode_std en el stage 0."
            )

        coef_loss = CoefLoss(cfg=loss_cfg, n_modes = atmosphere_cfg.n_modes,tel_diameter=telescope_cfg.diameter,tel_resolution=telescope_cfg.resolution,tel_pupil=telescope_pupil, mode_std=(global_mode_std if need_whiten else None),
                             device=device, dtype=precision.real)

        # -----------------------------
        # Stage 0 sanity plots (WFS)
        # -----------------------------
        if stage_idx == 0:
            with torch.no_grad():
                phi_test, zcoef_test = next(iter(val_loader))
                phi_test = phi_test.to(device=device, dtype=precision.real)
                I = WFS.propagate(phi=phi_test, pupil=telescope_pupil,no_crop=True)
                if train_cfg.noise:
                    I = noise_pipe(I).detach().cpu().numpy()
                else:
                    I = I.detach().cpu().numpy()
                fig_path = wfs_figures_path / "wfs_atmosphere.jpeg"
                plt.figure(figsize=(10, 5))
                plt.suptitle("ATMOSPHERE WFS")
                plt.subplot(1, 2, 1)
                plt.title("phi")
                plt.imshow(phi_test[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.subplot(1, 2, 2)
                plt.title("I")
                plt.imshow(I[0, 0])
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                plt.close()

                piston = telescope_pupil
                Ip = WFS.propagate(phi=piston, pupil=telescope_pupil,no_crop=True)
                if train_cfg.noise:
                    Ip = noise_pipe(Ip).detach().cpu().numpy()
                else:
                    Ip = Ip.detach().cpu().numpy()
                fig_path = wfs_figures_path / "wfs_piston.jpeg"
                plt.figure(figsize=(10, 5))
                plt.suptitle("PISTON WFS")
                plt.subplot(1, 2, 1)
                plt.title("piston")
                plt.imshow(piston[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.subplot(1, 2, 2)
                plt.title("I")
                plt.imshow(Ip[0, 0])
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                plt.close()

                # first_mask

                mask = WFS.mask.detach().squeeze().cpu()

                fig_path = wfs_figures_path / "mask_e0.jpeg"
                plt.figure(figsize=(5,5))
                plt.suptitle("Mask_e0")
                plt.title("FOURIER_ZERNIKE_MASK")
                plt.imshow(mask)
                plt.axis("off")
                plt.savefig(fig_path, dpi = 200, bbox_inches = "tight")
                plt.close()

        # -----------------------------
        # Optimizer + Scheduler
        # -----------------------------
        lr = float(getattr(train_cfg, "lr", 1e-4))

        # weight decay razonable para la red
        wd = float(getattr(train_cfg, "weight_decay", 0.0))

        epochs = int(getattr(train_cfg, "epochs", 10))

        optimizer = torch.optim.Adam(
            NN.parameters(),
            lr=lr,
            weight_decay=wd
        )

        lr_gamma = getattr(train_cfg, "lr_gamma", 0.9)
        scheduler = None
        if lr_gamma is not None:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer,
                gamma=float(lr_gamma)
            )

        optimizer_wfs = None
        scheduler_wfs = None

        lr_wfs = float(wfs_cfg.mask_lr)

        # weight decay razonable para el DE
        wd_wfs = float(getattr(train_cfg, "weight_decay_wfs", 1e-5))

        optimizer_wfs = torch.optim.Adam(
            WFS.parameters(),
            lr=lr_wfs,
            
        )

        if lr_gamma is not None:
            scheduler_wfs = torch.optim.lr_scheduler.ExponentialLR(
                optimizer_wfs,
                gamma=float(lr_gamma)
            )

        # -----------------------------
        # Train / Val
        # -----------------------------
        train_loss_hist = []
        val_loss_hist = []

        train_rmse_raw_hist = []
        val_rmse_raw_hist = []

        train_rmse_white_hist = []
        val_rmse_white_hist = []

        train_rmse_raw_last_hist = []
        val_rmse_raw_last_hist = []

        train_rmse_white_last_hist = []
        val_rmse_white_last_hist = []

        last_val_pack = None
        best_val_loss = 1e12


        wfs_update_every = wfs_cfg.update_every
        lambda_roi = wfs_cfg.lambda_roi
        lambda_lap = wfs_cfg.lambda_lap

        for epoch in range(epochs):
            train_wfs_this_epoch = (epoch % wfs_update_every == 0)
            noise_flag = True if (train_cfg.enable_noise <= epoch) else train_cfg.noise

            # =====================================================
            # TRAIN
            # =====================================================
            NN.train()
            running_loss = 0.0

            running_rmse_raw_first = 0.0
            running_rmse_white_first = 0.0

            running_rmse_raw_last = 0.0
            running_rmse_white_last = 0.0

            n_batches = 0
            
            pbar = tqdm(train_loader, desc=f"[stage {stage_idx}] train epoch {epoch+1}/{epochs}", leave=False)

            for phi, zCoef in pbar:
                phi = phi.to(device=device, dtype=precision.real, non_blocking=True) * telescope_pupil
                zCoef = zCoef.to(device=device, dtype=precision.real, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if (optimizer_wfs is not None) and (train_wfs_this_epoch):
                    optimizer_wfs.zero_grad(set_to_none=True)

                total_loss = 0.0
                step_logs = []

                # regularización laplaciana del DOE efectivo
                de_phase = WFS.get_de_phase()
                loss_lap = lambda_lap * laplacian_loss_2d(de_phase)

                # -------------------------------------------------
                # STEP 0: OPEN LOOP
                # -------------------------------------------------
                I_full, I = WFS.propagate(phi=phi, pupil=telescope_pupil, return_both=True)

                loss_roi0, eta0 = WFS.roi_efficiency_loss(I_full)

                if noise_flag:
                    I = noise_pipe(I)
                I = norm_I(I, stage_cfg.train.norm_type)

                zPred = NN(I)
                loss0, logs0 = coef_loss(zPred, zCoef, phi)

                total_loss = total_loss + loss0 + lambda_roi * loss_roi0

                step_logs.append({
                    **logs0,
                    "roi_loss": float(loss_roi0.detach().cpu()),
                    "roi_eta": float(eta0.detach().cpu()),
                    "lap_loss": float(loss_lap.detach().cpu()),
                })

                # -------------------------------------------------
                # CLOSED-LOOP RESIDUAL STATES
                # Each new state is frozen before next step
                # -------------------------------------------------
                phi_state = phi
                z_state = zCoef
                z_apply = zPred

                for iter_cl in range(stage_cfg.train.cl_iter):
                    with torch.no_grad():
                        phi_state = phi_state - zernike_compose_torch(
                            zernike_phi_vector=z_apply,
                            zComposeMat=zComposeMat
                        )
                        phi_state = phi_state * telescope_pupil

                        z_state = z_state - z_apply

                    I_cl_full, I_cl = WFS.propagate(phi=phi_state, pupil=telescope_pupil, return_both=True)

                    loss_roi_cl, eta_cl = WFS.roi_efficiency_loss(I_cl_full)

                    if noise_flag:
                        I_cl = noise_pipe(I_cl)
                    I_cl = norm_I(I_cl, stage_cfg.train.norm_type)

                    z_apply = NN(I_cl)

                    loss_cl, logs_cl = coef_loss(z_apply, z_state, phi_state)
                    total_loss = total_loss + loss_cl + lambda_roi * loss_roi_cl
                    step_logs.append({
                        **logs_cl,
                        "roi_loss": float(loss_roi_cl.detach().cpu()),
                        "roi_eta": float(eta_cl.detach().cpu()),
                        "lap_loss": float(loss_lap.detach().cpu()),
                    })

                # agregar laplaciano una sola vez por batch
                total_loss = total_loss + loss_lap

                # promedio para mantener estable la escala del gradiente
                total_loss = total_loss / (stage_cfg.train.cl_iter + 1)

                total_loss.backward()

                optimizer.step()
                if (optimizer_wfs is not None) and (train_wfs_this_epoch) :
                    optimizer_wfs.step()

                # logs
                running_loss += float(total_loss.detach().cpu())

                running_rmse_raw_first += step_logs[0]["rmse_raw"]
                running_rmse_raw_last += step_logs[-1]["rmse_raw"]

                if need_whiten:
                    running_rmse_white_first += step_logs[0]["rmse_white"]
                    running_rmse_white_last += step_logs[-1]["rmse_white"]

                n_batches += 1

                pbar.set_postfix(
                    loss=running_loss / max(n_batches, 1),
                    rmse0=running_rmse_raw_first / max(n_batches, 1),
                    rmse_last=running_rmse_raw_last / max(n_batches, 1),
                    roi_eta=f"{step_logs[-1]['roi_eta']:.3f}",
                    roi_loss=f"{step_logs[-1]['roi_loss']:.3e}",
                    lap=f"{step_logs[-1]['lap_loss']:.3e}",
                )

            train_loss_epoch = running_loss / max(n_batches, 1)
            train_rmse_raw_epoch = running_rmse_raw_first / max(n_batches, 1)
            train_rmse_raw_last_epoch = running_rmse_raw_last / max(n_batches, 1)

            if need_whiten:
                train_rmse_white_epoch = running_rmse_white_first / max(n_batches, 1)
                train_rmse_white_last_epoch = running_rmse_white_last / max(n_batches, 1)
            else:
                train_rmse_white_epoch = float("nan")
                train_rmse_white_last_epoch = float("nan")

            train_loss_hist.append(train_loss_epoch)
            train_rmse_raw_hist.append(train_rmse_raw_epoch)
            train_rmse_white_hist.append(train_rmse_white_epoch)
            train_rmse_raw_last_hist.append(train_rmse_raw_last_epoch)
            train_rmse_white_last_hist.append(train_rmse_white_last_epoch)

            # =====================================================
            # VAL
            # =====================================================
            NN.eval()
            running_loss = 0.0

            running_rmse_raw_first = 0.0
            running_rmse_white_first = 0.0

            running_rmse_raw_last = 0.0
            running_rmse_white_last = 0.0

            n_batches = 0

            pbar = tqdm(val_loader, desc=f"[stage {stage_idx}] val   epoch {epoch+1}/{epochs}", leave=False)

            with torch.no_grad():
                for phi, zCoef in pbar:
                    phi = phi.to(device=device, dtype=precision.real, non_blocking=True) * telescope_pupil
                    zCoef = zCoef.to(device=device, dtype=precision.real, non_blocking=True)

                    total_loss = 0.0
                    step_logs = []

                    # regularización laplaciana del DOE efectivo
                    de_phase = WFS.get_de_phase()
                    loss_lap = lambda_lap * laplacian_loss_2d(de_phase)

                    # ---------------------------------------------
                    # STEP 0: OPEN LOOP
                    # ---------------------------------------------
                    I_full, I = WFS.propagate(phi=phi, pupil=telescope_pupil, return_both=True)

                    loss_roi0, eta0 = WFS.roi_efficiency_loss(I_full)

                    if noise_flag:
                        I = noise_pipe(I)
                    I = norm_I(I, stage_cfg.train.norm_type)

                    zPred = NN(I)
                    loss0, logs0 = coef_loss(zPred, zCoef, phi)
                    total_loss = total_loss + loss0 + lambda_roi * loss_roi0
                    step_logs.append({
                        **logs0,
                        "roi_loss": float(loss_roi0.detach().cpu()),
                        "roi_eta": float(eta0.detach().cpu()),
                        "lap_loss": float(loss_lap.detach().cpu()),
                    })

                    # ---------------------------------------------
                    # CLOSED-LOOP RESIDUAL STATES
                    # ---------------------------------------------
                    phi_state = phi
                    z_state = zCoef
                    z_apply = zPred

                    I_last_for_debug = I
                    zPred_last_for_debug = zPred
                    zTrue_last_for_debug = zCoef
                    phi_last_for_debug = phi_state

                    for iter_cl in range(stage_cfg.train.cl_iter):
                        phi_state = phi_state - zernike_compose_torch(
                            zernike_phi_vector=z_apply,
                            zComposeMat=zComposeMat
                        )
                        phi_state = phi_state * telescope_pupil

                        z_state = z_state - z_apply

                        I_cl_full, I_cl = WFS.propagate(phi=phi_state, pupil=telescope_pupil, return_both=True)

                        loss_roi_cl, eta_cl = WFS.roi_efficiency_loss(I_cl_full)

                        if noise_flag:
                            I_cl = noise_pipe(I_cl)
                        I_cl = norm_I(I_cl, stage_cfg.train.norm_type)

                        z_apply = NN(I_cl)

                        loss_cl, logs_cl = coef_loss(z_apply, z_state, phi_state)
                        total_loss = total_loss + loss_cl + lambda_roi * loss_roi_cl
                        step_logs.append({
                            **logs_cl,
                            "roi_loss": float(loss_roi_cl.detach().cpu()),
                            "roi_eta": float(eta_cl.detach().cpu()),
                            "lap_loss": float(loss_lap.detach().cpu()),
                        })

                    total_loss = total_loss + loss_lap
                    total_loss = total_loss / (stage_cfg.train.cl_iter + 1)

                    running_loss += float(total_loss.detach().cpu())

                    running_rmse_raw_first += step_logs[0]["rmse_raw"]
                    running_rmse_raw_last += step_logs[-1]["rmse_raw"]

                    if need_whiten:
                        running_rmse_white_first += step_logs[0]["rmse_white"]
                        running_rmse_white_last += step_logs[-1]["rmse_white"]

                    n_batches += 1

                    pbar.set_postfix(
                        loss=running_loss / max(n_batches, 1),
                        rmse0=running_rmse_raw_first / max(n_batches, 1),
                        rmse_last=running_rmse_raw_last / max(n_batches, 1),
                        roi_eta=f"{step_logs[-1]['roi_eta']:.3f}",
                        roi_loss=f"{step_logs[-1]['roi_loss']:.3e}",
                        lap=f"{step_logs[-1]['lap_loss']:.3e}",
                    )

                    # guardar último batch para debug plot
                    last_val_pack = (
                        phi_last_for_debug[-1:].detach().cpu(),      # (1,1,N,N)
                        I_last_for_debug[-1:].detach().cpu(),        # (1,1,?,?)
                        zPred_last_for_debug[-1:].detach().cpu(),    # (1,M)
                        zTrue_last_for_debug[-1:].detach().cpu(),    # (1,M)
                    )

                # snapshot último sample del último batch
                last_z_true = zTrue_last_for_debug[-1].detach()
                last_z_est  = zPred_last_for_debug[-1].detach()

                save_val_last_zcoef_plot(
                    stage_path=stage_figures_path,
                    epoch=epoch,
                    z_true_1d=last_z_true,
                    z_est_1d=last_z_est,
                    filename="val_last_zcoef.png",
                )

            val_loss_epoch = running_loss / max(n_batches, 1)
            val_rmse_raw_epoch = running_rmse_raw_first / max(n_batches, 1)
            val_rmse_raw_last_epoch = running_rmse_raw_last / max(n_batches, 1)

            if need_whiten:
                val_rmse_white_epoch = running_rmse_white_first / max(n_batches, 1)
                val_rmse_white_last_epoch = running_rmse_white_last / max(n_batches, 1)
            else:
                val_rmse_white_epoch = float("nan")
                val_rmse_white_last_epoch = float("nan")

            val_loss_hist.append(val_loss_epoch)
            val_rmse_raw_hist.append(val_rmse_raw_epoch)
            val_rmse_white_hist.append(val_rmse_white_epoch)
            val_rmse_raw_last_hist.append(val_rmse_raw_last_epoch)
            val_rmse_white_last_hist.append(val_rmse_white_last_epoch)

            # =====================================================
            # SCHEDULERS
            # =====================================================
            if scheduler is not None:
                scheduler.step()

            if scheduler_wfs is not None and train_wfs_this_epoch:
                scheduler_wfs.step()

            # =====================================================
            # SAVE WFS FIGURES
            # =====================================================
            if train_wfs_this_epoch:
                with torch.no_grad():
                    mask = WFS.mask.detach().squeeze().cpu()
                    fig_path = wfs_figures_path / "mask_eN_angle.jpeg"
                    plt.figure(figsize=(5, 5))
                    plt.suptitle(f"Mask_e_{epoch}")
                    plt.title("FOURIER_MASK")
                    plt.imshow(mask,cmap="jet")
                    plt.axis("off")
                    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                    plt.close()

                    mask = WFS.DE.detach().squeeze().cpu()
                    fig_path = wfs_figures_path / "mask_eN.jpeg"
                    plt.figure(figsize=(5, 5))
                    plt.suptitle(f"Mask_e_{epoch}")
                    plt.title("FOURIER_MASK")
                    plt.imshow(mask,cmap="jet")
                    plt.axis("off")
                    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                    plt.close()



                    piston = telescope_pupil
                    Ip = WFS.propagate(phi=piston, pupil=telescope_pupil, no_crop=True)

                    if noise_flag:
                        Ip = noise_pipe(Ip).detach().cpu().numpy()
                    else:
                        Ip = Ip.detach().cpu().numpy()

                    fig_path = wfs_figures_path / "wfs_piston.jpeg"
                    plt.figure(figsize=(10, 5))
                    plt.suptitle("PISTON WFS")
                    plt.subplot(1, 2, 1)
                    plt.title("piston")
                    plt.imshow(piston[0, 0].detach().cpu().numpy())
                    plt.axis("off")
                    plt.subplot(1, 2, 2)
                    plt.title("I")
                    plt.imshow(Ip[0, 0])
                    plt.axis("off")
                    plt.tight_layout()
                    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                    plt.close()

                    a = 5
                    for n in range(12):
                        plt.figure(figsize=(10, 10))

                        z_vector = torch.zeros((1, 1, stages_cfg[0].atmosphere.n_modes), dtype=precision.real, device=device)
                        z_vector[0, 0, n] = a

                        z_phi_p = zernike_compose_torch(z_vector, zComposeMat)
                        z_phi_n = zernike_compose_torch(-z_vector, zComposeMat)

                        Ip = WFS.propagate(pupil=telescope_pupil, phi=z_phi_p, no_crop=True)
                        In = WFS.propagate(pupil=telescope_pupil, phi=z_phi_n, no_crop=True)

                        plt.subplot(2, 2, 1)
                        plt.imshow(z_phi_p.squeeze().detach().cpu())
                        plt.title(f"Z {n} | AMP {a}")
                        plt.axis("off")

                        plt.subplot(2, 2, 2)
                        plt.imshow(Ip.detach().squeeze().cpu())
                        plt.title("Pyramid Prop")
                        plt.axis("off")

                        plt.subplot(2, 2, 3)
                        plt.imshow(z_phi_n.squeeze().detach().cpu())
                        plt.title(f"Z {n} | AMP {-a}")
                        plt.axis("off")

                        plt.subplot(2, 2, 4)
                        plt.imshow(In.detach().squeeze().cpu())
                        plt.title("Pyramid Prop")
                        plt.axis("off")

                        plt.tight_layout()
                        plt.savefig(wfs_zernike_figures_path / f"Z{int(n)}", dpi=200, bbox_inches="tight")
                        plt.close()

            # =====================================================
            # SAVE CURVES + HISTORY
            # =====================================================
            _save_curve(
                stage_path=stage_figures_path,
                train_rmse=train_rmse_raw_hist,
                val_rmse=val_rmse_raw_hist,
                train_rmse_w=(train_rmse_white_hist if need_whiten else None),
                val_rmse_w=(val_rmse_white_hist if need_whiten else None),
                title=f"Stage {stage_idx} - metric={getattr(loss_cfg,'metric','rmse')} norm={getattr(loss_cfg,'mode_norm','raw')}",
            )

            torch.save(
                {
                    "train_loss": train_loss_hist,
                    "train_rmse_raw": train_rmse_raw_hist,
                    "train_rmse_white": train_rmse_white_hist,
                    "train_rmse_raw_last": train_rmse_raw_last_hist,
                    "train_rmse_white_last": train_rmse_white_last_hist,
                    "val_loss": val_loss_hist,
                    "val_rmse_raw": val_rmse_raw_hist,
                    "val_rmse_white": val_rmse_white_hist,
                    "val_rmse_raw_last": val_rmse_raw_last_hist,
                    "val_rmse_white_last": val_rmse_white_last_hist,
                    "need_whiten": need_whiten,
                    "global_mode_std_path": str(global_mode_std_path) if global_mode_std_path is not None else None,
                    "lr": lr,
                    "weight_decay": wd,
                    "weight_decay_wfs": wd_wfs,
                    "epochs": epochs,
                    "cl_iter": stage_cfg.train.cl_iter,
                    "lambda_roi": lambda_roi,
                    "lambda_lap": lambda_lap,
                },
                str(stage_figures_path / "history.pt"),
            )

            # =====================================================
            # SAVE BEST MODEL
            # =====================================================
            if val_loss_epoch < best_val_loss:
                best_val_loss = val_loss_epoch
                NN.save_full(str(stage_model_path / "model_full.pt"))
                torch.save(WFS, wfs_path / "WFS.pt")

            # =====================================================
            # DEBUG PLOT FINAL
            # =====================================================
            if last_val_pack is not None:
                phi_last, I_last, zpred_last, ztrue_last = last_val_pack

                I_last_full = WFS.propagate(
                    pupil=telescope_pupil,
                    phi=phi_last.to(device=device, dtype=precision.real),
                    no_crop=True
                )

                if noise_flag:
                    I_last_full = noise_pipe(I_last_full).detach().cpu()
                else:
                    I_last_full = I_last_full.detach().cpu()

                _save_debug_val_plot(
                    stage_figures_path,
                    phi_last.detach().cpu(),
                    I_last_full,
                    zpred_last,
                    ztrue_last,
                    stage_idx
                )

        # log stage
        _save_text(
            stage_path / "stage_info.txt",
            "\n".join(
                [
                    f"expName: {expName}",
                    f"pid: {pid}",
                    f"stage_idx: {stage_idx}",
                    f"dataset_path: {dataset_path}",
                    f"need_whiten: {need_whiten}",
                    f"mode_std_path: {str(global_mode_std_path) if global_mode_std_path else None}",
                    f"lr: {lr}",
                    f"weight_decay: {wd}",
                    f"epochs: {epochs}",
                    f"cl_iter: {stage_cfg.train.cl_iter}",
                    f"metric: {getattr(loss_cfg,'metric','rmse')}",
                    f"mode_norm: {getattr(loss_cfg,'mode_norm','raw')}",
                    f"mode_power: {getattr(loss_cfg,'mode_power',1)}",
                ]
            ),
        )

        stage_idx += 1


if __name__ == "__main__":
    main()