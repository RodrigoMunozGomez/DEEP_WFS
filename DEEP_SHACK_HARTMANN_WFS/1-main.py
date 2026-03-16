# 1-main.py
from __future__ import annotations

import os
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from DATASET.dataset_generation import generate_atmosphere_dataset
from DATASET.dataset_loader import train_val_loader
from SHACK_HARTMANN.functions_sh_torch import merge_rowmajor
from GENERAL_FUNCTIONS.functions_torch import circular_pupil, get_precision,norm_I

from config import get_config, save_run_info
from NN.model_manager import ModelManager
from SHACK_HARTMANN.SH_WFS import SH

from losses import CoefLoss

import torch
import matplotlib.pyplot as plt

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
    fig_path = stage_path / "val_last_debug.png"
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
    wfs_cfg = cfg.sh
    model_cfg = cfg.model
    stages_cfg = cfg.stages

    device = par.device
    expName = par.expName
    pid = os.getpid()

    # precisión global tomada desde stage 0
    precision = get_precision(stages_cfg[0].train.precision)

    telescope_pupil = circular_pupil(
        n=telescope_cfg.resolution, device=device, dtype=precision.real
    ).unsqueeze(0).unsqueeze(0)

    # -----------------------------
    # WFS
    # -----------------------------
    WFS = SH(
        device=device,
        wavelength=source_cfg.wavelength,
        pixel_pitch=source_cfg.pixel_pitch,
        precision=precision,
        pupil_px=telescope_cfg.resolution,
        nLenses=wfs_cfg.side_lenses,
        microLens_focal_length=wfs_cfg.ml_focal_length,
        microlens_pupil_type=wfs_cfg.ml_pupil_type,
        samp=wfs_cfg.samp,
        return_type=wfs_cfg.return_type,
    )

    # Si vas a mergear pupils -> full frame antes de NN, el input_shape debe ser el mergeado
    wfs_output_shape = WFS.piston_circle_prop.shape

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
        f"Side_Lenses_{wfs_cfg.side_lenses}/"
    )
    save_run_info(cfg=cfg, out_dir=experiment_path, run_name="config")
    _save_text(Path(experiment_path) / "pid.txt", str(pid))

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
            f"/data2/rmunoz/desktop/DEEP_WFS/DATASET/ATMOSPHERE/{train_cfg.precision}/"
            f"D_TEL_{telescope_cfg.diameter}/"
            f"nRes_{telescope_cfg.resolution}/"
            f"Dr0_{atmosphere_cfg.dr0_range[0]}_{atmosphere_cfg.dr0_range[1]}/"
            f"Samples_{atmosphere_cfg.n_samples}/"
            f"nModes_{atmosphere_cfg.n_modes}/"
        )

        if not dataset_path.exists():
            generate_atmosphere_dataset(
                str(dataset_path.resolve()),
                device=device,
                dtype=precision.real,
                nModes=atmosphere_cfg.n_modes,
                dr0_range=atmosphere_cfg.dr0_range,
                diameter=telescope_cfg.diameter,
                nSamples=atmosphere_cfg.n_samples,
                nRes=telescope_cfg.resolution,
                l0=atmosphere_cfg.l0,
                L0=atmosphere_cfg.L0,
            )

        # -----------------------------
        # Stage dir
        # -----------------------------
        stage_path = Path(experiment_path) / f"stage_{stage_idx}"
        stage_path.mkdir(parents=True, exist_ok=True)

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

        coef_loss = CoefLoss(cfg=loss_cfg, mode_std=(global_mode_std if need_whiten else None),
                             device=device, dtype=precision.real)

        # -----------------------------
        # Stage 0 sanity plots (WFS)
        # -----------------------------
        if stage_idx == 0:
            with torch.no_grad():
                phi_test, zcoef_test = next(iter(val_loader))
                phi_test = phi_test[0, 0].unsqueeze(0).unsqueeze(0).to(device=device, dtype=precision.real)
                I = WFS.propagate(phi=phi_test, pupil=telescope_pupil)
                if wfs_cfg.return_type == "pupils":
                    I = merge_rowmajor(I, wfs_cfg.side_lenses)

                fig_path = Path(experiment_path) / "wfs_atmosphere.jpeg"
                plt.figure(figsize=(10, 5))
                plt.suptitle("ATMOSPHERE WFS")
                plt.subplot(1, 2, 1)
                plt.title("phi")
                plt.imshow(phi_test[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.subplot(1, 2, 2)
                plt.title("I")
                plt.imshow(I[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                plt.close()

                piston = WFS.piston_circle.to(device=device, dtype=precision.real)
                Ip = WFS.propagate(phi=piston, pupil=telescope_pupil)
                if wfs_cfg.return_type == "pupils":
                    Ip = merge_rowmajor(Ip, wfs_cfg.side_lenses)

                fig_path = Path(experiment_path) / "wfs_piston.jpeg"
                plt.figure(figsize=(10, 5))
                plt.suptitle("PISTON WFS")
                plt.subplot(1, 2, 1)
                plt.title("piston")
                plt.imshow(piston[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.subplot(1, 2, 2)
                plt.title("I")
                plt.imshow(Ip[0, 0].detach().cpu().numpy())
                plt.axis("off")
                plt.tight_layout()
                plt.savefig(fig_path, dpi=200, bbox_inches="tight")
                plt.close()

        # -----------------------------
        # Optimizer + Scheduler
        # -----------------------------
        lr = float(getattr(train_cfg, "lr", 1e-4))
        wd = float(getattr(train_cfg, "weight_decay", 0.0))
        epochs = int(getattr(train_cfg, "epochs", 10))

        optimizer = torch.optim.Adam(NN.parameters(), lr=lr, weight_decay=wd)

        lr_gamma = getattr(train_cfg, "lr_gamma", None)  # opcional
        scheduler = None
        if lr_gamma is not None:
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(lr_gamma))

        # -----------------------------
        # Train / Val
        # -----------------------------
        train_loss_hist = []
        val_loss_hist = []
        train_rmse_raw_hist = []
        val_rmse_raw_hist = []
        train_rmse_white_hist = []
        val_rmse_white_hist = []

        last_val_pack = None

        print(stage_cfg.train.norm_type)

        for epoch in range(epochs):
            # ---- Train ----
            NN.train()
            running_loss = 0.0
            running_rmse_raw = 0.0
            running_rmse_white = 0.0
            n_batches = 0

            pbar = tqdm(train_loader, desc=f"[stage {stage_idx}] train epoch {epoch+1}/{epochs}", leave=False)
            for phi, zCoef in pbar:
                phi = phi.to(device=device, dtype=precision.real, non_blocking=True)
                zCoef = zCoef.to(device=device, dtype=precision.real, non_blocking=True)

                I = WFS.propagate(phi=phi, pupil=telescope_pupil)
                I = norm_I(I,stage_cfg.train.norm_type)
                #if wfs_cfg.return_type == "pupils":
                #    I = merge_rowmajor(I, wfs_cfg.side_lenses)

                # FORWARD correcto: NN(input)
                zPred = NN(I)

                loss, logs = coef_loss(zPred, zCoef)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.detach().cpu())
                running_rmse_raw += logs["rmse_raw"]
                if need_whiten:
                    running_rmse_white += logs["rmse_white"]
                n_batches += 1

                pbar.set_postfix(loss=running_loss / max(n_batches, 1),
                                 rmse_raw=running_rmse_raw / max(n_batches, 1))

            train_loss_hist.append(running_loss / max(n_batches, 1))
            train_rmse_raw_hist.append(running_rmse_raw / max(n_batches, 1))
            train_rmse_white_hist.append(running_rmse_white / max(n_batches, 1) if need_whiten else float("nan"))

            # ---- Val ----
            NN.eval()
            running_loss = 0.0
            running_rmse_raw = 0.0
            running_rmse_white = 0.0
            n_batches = 0

            pbar = tqdm(val_loader, desc=f"[stage {stage_idx}] val   epoch {epoch+1}/{epochs}", leave=False)
            with torch.no_grad():
                for phi, zCoef in pbar:
                    phi = phi.to(device=device, dtype=precision.real, non_blocking=True)
                    zCoef = zCoef.to(device=device, dtype=precision.real, non_blocking=True)

                    I = WFS.propagate(phi=phi, pupil=telescope_pupil)
                    I = norm_I(I,stage_cfg.train.norm_type)

                    zPred = NN(I)
                    loss, logs = coef_loss(zPred, zCoef)

                    running_loss += float(loss.detach().cpu())
                    running_rmse_raw += logs["rmse_raw"]
                    if need_whiten:
                        running_rmse_white += logs["rmse_white"]
                    n_batches += 1

                    pbar.set_postfix(loss=running_loss / max(n_batches, 1),
                                     rmse_raw=running_rmse_raw / max(n_batches, 1))

                    # guardar el último batch de la última epoch para debug plot
                    last_val_pack = (
                        phi[-1:].detach().cpu(),   # (1,1,N,N)
                        I[-1:].detach().cpu(),     # (1,1,?,?)
                        zPred[-1:].detach().cpu(), # (1,M)
                        zCoef[-1:].detach().cpu(), # (1,M)
                    )
                    # --- snapshot: último sample del último batch ---
                last_z_true = zCoef[-1].detach()
                last_z_est  = zPred[-1].detach()
                save_val_last_zcoef_plot(
                    stage_path=stage_path,
                    epoch=epoch,                 # o epoch_idx, como lo llames tú
                    z_true_1d=last_z_true,
                    z_est_1d=last_z_est,
                    filename="val_last_zcoef.png",
                )


            val_loss_hist.append(running_loss / max(n_batches, 1))
            val_rmse_raw_hist.append(running_rmse_raw / max(n_batches, 1))
            val_rmse_white_hist.append(running_rmse_white / max(n_batches, 1) if need_whiten else float("nan"))

            # scheduler step por epoch
            if scheduler is not None:
                scheduler.step()

            # guardar curva + history (cada epoch)
            _save_curve(
                stage_path=stage_path,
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
                    "val_loss": val_loss_hist,
                    "val_rmse_raw": val_rmse_raw_hist,
                    "val_rmse_white": val_rmse_white_hist,
                    "need_whiten": need_whiten,
                    "global_mode_std_path": str(global_mode_std_path) if global_mode_std_path is not None else None,
                    "lr": lr,
                    "weight_decay": wd,
                    "epochs": epochs,
                },
                str(stage_path / "history.pt"),
            )

        # -----------------------------
        # Guardar debug plot final (última val)
        # -----------------------------
        if last_val_pack is not None:
            phi_last, I_last, zpred_last, ztrue_last = last_val_pack
            _save_debug_val_plot(stage_path, phi_last, I_last, zpred_last, ztrue_last, stage_idx)

        # -----------------------------
        # Guardar modelo (full + state_dict)
        # -----------------------------
        NN.save_full(str(stage_path / "model_full.pt"))  # guarda el objeto completo :contentReference[oaicite:6]{index=6}
        torch.save({"state_dict": NN.NN.state_dict()}, str(stage_path / "nn_state_dict.pt"))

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
                    f"metric: {getattr(loss_cfg,'metric','rmse')}",
                    f"mode_norm: {getattr(loss_cfg,'mode_norm','raw')}",
                    f"mode_power: {getattr(loss_cfg,'mode_power',1)}",
                ]
            ),
        )

        stage_idx += 1


if __name__ == "__main__":
    main()
