import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import imageio.v2 as imageio
import matplotlib.pyplot as plt

from GENERAL_FUNCTIONS.camera_noise import *
from GENERAL_FUNCTIONS.functions_torch import *
from NN.model_manager import ModelManager

from DATASET.evolutive_atmosphere_generation import get_evolutive_atmosphere
from DATASET.Zernike import get_zernike, zernike_compose_torch, zernike_decompose_torch


# =========================================================
# USER CONFIGURATION (EDIT THIS TOP BLOCK ONLY)
# =========================================================

# -------------------------
# Shared test configuration
# -------------------------
DEFAULT_TEST_NAME = "test_1"
DEFAULT_DEVICE = "cuda:0"

seed = 20

# closed loop parameters
n_samples = 250
cl_sample = 50

kp = 0.0
ki = 0.3

noise_flag = True

phase_colormap = "jet"
propagation_colormap = "jet"
psf_colormap = "jet"

# atmosphere parameters
r0 = 0.075
wind_speed      = [5, 10, 15]
wind_direction  = [0, 60, 120]
altitude        = [1, 10, 30]
fractional_r0   = [0.2, 0.3, 0.5]
L0              = 25
frame_rate      = 1000

# signo del lazo
loop_sign = -1.0   # si diverge, probar +1.0

# opcional: limitar el integrador para evitar windup
use_integrator_clamp = False
integrator_limit = 5.0

# -------------------------
# Models to compare
# -------------------------
MODELS_TO_TEST = [
        {
        "train_path": "./DEEP_FOURIER_WFS/TRAIN/single/nRes_128/nModes_209/Crop_125",
        "stage": 0,
        "Name": "crop_ratio_125",
    },
    {
        "train_path": "./DEEP_PYRAMID_WFS/TRAIN/single/nRes_128/nModes_209/PYR4",
        "stage": 0,
        "Name": "PYR4",
    },
]

# =========================================================
# PARSER
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Closed-loop PI comparison for multiple WFS models")
    parser.add_argument("--test_name", type=str, default=DEFAULT_TEST_NAME, help="Name of the test output folder")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Device to run the test on, e.g. cuda:0 or cpu")
    return parser.parse_args()


# =========================================================
# HELPERS
# =========================================================

def build_noise_pipe():
    return NoisePipeline(steps=[
        (gaussian_blur2d, {"sigma_px": 0.4, "ksize": 7}),
        (pixel_response_box, {"ksize": 3}),
        (to_expected_electrons_from_unit, {"peak_e": 145.0}),
        (add_background_e, {"bg_e": 0.9}),
        (shot_noise_poisson, {}),
        (read_noise_e, {"sigma_e": 0.7}),
        (clip_full_well_e, {"full_well_e": 255.0}),
        (electrons_to_dn, {"gain_e_per_dn": 1.0}),
        (add_bias_dn, {"bias_dn": 7.0}),
        (quantize_by_mode, {"mode": "Mono8", "use_ste": False}),
    ])


def load_model_bundle(model_info, device):
    train_path = model_info["train_path"]
    stage = model_info["stage"]

    nn_path = train_path + ("/stage_0/wts/model_full.pt" if stage is None else f"/stage_{stage}/wts/model_full.pt")
    config_path = train_path + "/config/all_cfg.pt"
    wfs_path = train_path + "/WFS/WFS.pt"

    cfg = torch.load(config_path, map_location="cpu")
    telescope_cfg = cfg["telescope_cfg"]
    wfs_cfg = cfg["wfs_cfg"]
    model_cfg = cfg["model_cfg"]
    stage_cfg = cfg["stages_cfg"][0 if stage is None else stage]
    atmosphere_cfg = stage_cfg["atmosphere"]
    train_cfg = stage_cfg["train"]

    precision = get_precision(train_cfg["precision"])

    WFS = torch.load(wfs_path, weights_only=False, map_location=device)
    
    NN = ModelManager().load_full(nn_path, device=device).eval()

    return {
        "cfg": cfg,
        "telescope_cfg": telescope_cfg,
        "wfs_cfg": wfs_cfg,
        "model_cfg": model_cfg,
        "stage_cfg": stage_cfg,
        "atmosphere_cfg": atmosphere_cfg,
        "train_cfg": train_cfg,
        "precision": precision,
        "WFS": WFS,
        "NN": NN,
    }


@torch.no_grad()
def remove_piston(phi, pupil):
    mask = (pupil > 0).to(phi.dtype)
    denom = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    piston = (phi * mask).sum(dim=(-2, -1), keepdim=True) / denom
    return (phi - piston) * mask


@torch.no_grad()
def get_wfe_rms(phi, pupil):
    phi0 = remove_piston(phi, pupil)
    mask = (pupil > 0).to(phi0.dtype)
    denom = mask.sum(dim=(-2, -1)).clamp_min(1.0)
    rms = torch.sqrt((phi0.pow(2) * mask).sum(dim=(-2, -1)) / denom)
    return rms.squeeze(1).cpu()


@torch.no_grad()
def get_strehl_from_psf(I_psf, I_psf_ref_peak):
    peak = I_psf.amax(dim=(-2, -1)).squeeze(1)
    strehl = peak / max(float(I_psf_ref_peak), 1e-12)
    return strehl.cpu()


def _prepare_vis_tensor(x, use_log=False, range_min_max=False):
    x = x.detach()

    if use_log:
        x = torch.log10(x.clamp_min(1e-12))

    x = x.squeeze(1)

    if range_min_max is False:
        vmin = float(x.min().item())
        vmax = float(x.max().item())
    else:
        vmin = None
        vmax = None

    return x.detach().cpu().numpy().astype(np.float32), vmin, vmax


def save_transition_gif_fast(
    tensor_all,
    loop_closed_flag,
    out_path,
    cmap="hot",
    fps=15,
    use_log=False,
    range_min_max=False,
):
    x_vis, vmin, vmax = _prepare_vis_tensor(
        tensor_all,
        use_log=use_log,
        range_min_max=range_min_max
    )

    cmap_obj = plt.get_cmap(cmap)
    frames = []

    for k in tqdm(range(x_vis.shape[0]), desc=f"Saving GIF: {os.path.basename(out_path)}", leave=False):
        img = x_vis[k]

        if vmin is None or vmax is None:
            mn = np.min(img)
            mx = np.max(img)
        else:
            mn = vmin
            mx = vmax

        if np.isclose(mx, mn):
            norm = np.zeros_like(img, dtype=np.float32)
        else:
            norm = np.clip((img - mn) / (mx - mn), 0.0, 1.0)

        rgb = cmap_obj(norm)[..., :3]
        rgb = (255.0 * rgb).astype(np.uint8)
        frames.append(rgb)

    imageio.mimsave(out_path, frames, fps=fps, loop=0)


def save_metric_plot(y_open, y_closed, y_ideal, ylabel, out_path, Name="", cl_sample=0):
    x = np.arange(len(y_open))

    y_open   = y_open.detach().cpu().numpy()
    y_closed = y_closed.detach().cpu().numpy()
    y_ideal  = y_ideal.detach().cpu().numpy()

    plt.figure(figsize=(12, 6))
    plt.plot(x, y_open,   label="Open-loop residual", linewidth=1.8)
    plt.plot(x, y_closed, label="Closed-loop residual", linewidth=1.8)
    plt.plot(x, y_ideal,  label="Ideal residual", linewidth=1.8)
    plt.axvline(cl_sample-1, linestyle="--", linewidth=1.2, color="k", alpha=0.7, label="Loop closes")
    plt.xlabel("Sample")
    plt.ylabel(ylabel)
    plt.title(f"{Name} | {ylabel}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_comparative_plot(y_open, y_ideal, model_curves_dict, ylabel, out_path, cl_sample=0):
    x = np.arange(len(y_open))

    y_open  = y_open.detach().cpu().numpy()
    y_ideal = y_ideal.detach().cpu().numpy()

    plt.figure(figsize=(13, 6))
    plt.plot(x, y_open,  label="Open-loop residual", linewidth=2.2)
    plt.plot(x, y_ideal, label="Ideal residual", linewidth=2.2)

    for model_name, y_model in model_curves_dict.items():
        y_model = y_model.detach().cpu().numpy()
        plt.plot(x, y_model, label=model_name, linewidth=1.8)

    plt.axvline(cl_sample, linestyle="--", linewidth=1.2, color="k", alpha=0.7, label="Loop closes")
    plt.xlabel("Sample")
    plt.ylabel(ylabel)
    plt.title(f"Model comparison | {ylabel}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def get_psf(telescope_pupil=None, phi=None, fovPx=None):
    phi_phasor = telescope_pupil * torch.exp(1j * phi)
    phi_phasor_padded = pad2size(phi_phasor, (fovPx, fovPx))
    psf = torch.fft.fftshift(torch.fft.fft2(phi_phasor_padded), dim=(-2, -1))
    I_psf = torch.abs(psf) ** 2
    return I_psf.cpu()


def build_forward_pipe(WFS, NN, noise_pipe, norm_type, noise_flag):
    def forward_pipe(telescope_pupil=None, phi=None):
        I_full, I_crop = WFS.propagate(pupil=telescope_pupil, phi=phi, return_both=True)

        if noise_flag:
            I_full = noise_pipe(I_full)
            I_crop = noise_pipe(I_crop)

        I_full = norm_I(I_full, norm=norm_type)
        I_crop = norm_I(I_crop, norm=norm_type)

        with torch.no_grad():
            zEst = NN(I_crop).detach()

        return zEst.cpu(), I_full.cpu()

    return forward_pipe


def clamp_integrator(x, limit):
    if limit is None:
        return x
    return torch.clamp(x, min=-limit, max=limit)


def run_closed_loop_single_model(
    model_info,
    bundle,
    evolutive_phi,
    telescope_pupil,
    zDecomposeMat,
    zComposeMat,
    output_model_test_path,
    I_psf_ref_peak,
    noise_pipe,
    device,
    shared_precision,
    save_artifacts=True
):
    Name = model_info["Name"]
    train_cfg = bundle["train_cfg"]
    atmosphere_cfg = bundle["atmosphere_cfg"]
    WFS = bundle["WFS"]
    NN = bundle["NN"]
    telescope_cfg = bundle["telescope_cfg"]

    os.makedirs(output_model_test_path, exist_ok=True)

    forward_pipe = build_forward_pipe(
        WFS=WFS,
        NN=NN,
        noise_pipe=noise_pipe,
        norm_type=train_cfg["norm_type"],
        noise_flag=noise_flag,
    )

    H = telescope_cfg["resolution"]
    W = telescope_cfg["resolution"]
    fovPx = telescope_cfg["resolution"] * 4

    with torch.no_grad():
        phi_test = evolutive_phi[0, 0, ...].unsqueeze(0).unsqueeze(0).to(device=device, dtype=shared_precision.real)
        _, I_full_test = forward_pipe(telescope_pupil=telescope_pupil, phi=phi_test)
    IpropH = I_full_test.shape[-2]
    IpropW = I_full_test.shape[-1]

    psf_transition_all = torch.empty((n_samples, 1, fovPx, fovPx), dtype=shared_precision.real)
    phi_transition_all = torch.empty((n_samples, 1, H, W), dtype=shared_precision.real)
    I_transition_all   = torch.empty((n_samples, 1, IpropH, IpropW), dtype=shared_precision.real)

    wfe_open   = torch.empty(n_samples, dtype=shared_precision.real)
    wfe_closed = torch.empty(n_samples, dtype=shared_precision.real)
    wfe_ideal  = torch.empty(n_samples, dtype=shared_precision.real)

    strehl_open   = torch.empty(n_samples, dtype=shared_precision.real)
    strehl_closed = torch.empty(n_samples, dtype=shared_precision.real)
    strehl_ideal  = torch.empty(n_samples, dtype=shared_precision.real)

    loop_closed_flag = torch.zeros(n_samples, dtype=torch.bool)

    n_modes = atmosphere_cfg["n_modes"]

    # estado del integrador PI
    u_integral = torch.zeros((1, n_modes), dtype=shared_precision.real, device=device)

    loop_pbar = tqdm(range(n_samples), desc=f"Closed loop | {Name}", leave=True)

    for n in loop_pbar:
        phi_atm = evolutive_phi[n, 0, ...].unsqueeze(0).unsqueeze(0).to(device=device, dtype=shared_precision.real)
        phi_atm = phi_atm * telescope_pupil

        # -------------------------
        # OPEN LOOP
        # -------------------------
        phi_open = remove_piston(phi_atm, telescope_pupil)
        psf_open = get_psf(telescope_pupil=telescope_pupil, phi=phi_open, fovPx=fovPx)
        _, I_open = forward_pipe(telescope_pupil=telescope_pupil, phi=phi_open)

        wfe_open[n] = get_wfe_rms(phi_open.cpu(), telescope_pupil.cpu())[0]
        strehl_open[n] = get_strehl_from_psf(psf_open, I_psf_ref_peak)[0]

        # -------------------------
        # IDEAL LOOP (limitado por modos)
        # -------------------------
        z_ideal = zernike_decompose_torch(phi=phi_atm, zDecomposeMat=zDecomposeMat)
        phi_ideal_cmd = zernike_compose_torch(zernike_phi_vector=z_ideal, zComposeMat=zComposeMat)
        phi_ideal_res = remove_piston((phi_atm - phi_ideal_cmd) * telescope_pupil, telescope_pupil)
        psf_ideal = get_psf(telescope_pupil=telescope_pupil, phi=phi_ideal_res, fovPx=fovPx)

        wfe_ideal[n] = get_wfe_rms(phi_ideal_res.cpu(), telescope_pupil.cpu())[0]
        strehl_ideal[n] = get_strehl_from_psf(psf_ideal, I_psf_ref_peak)[0]

        if n < cl_sample:
            phi_current = phi_open
            psf_current = psf_open
            I_current   = I_open

            wfe_closed[n] = wfe_open[n]
            strehl_closed[n] = strehl_open[n]
            loop_closed_flag[n] = False

        else:
            loop_closed_flag[n] = True

            # comando actualmente aplicado al sistema
            u_command_current = u_integral
            phi_cmd_current = zernike_compose_torch(
                zernike_phi_vector=u_command_current,
                zComposeMat=zComposeMat
            )

            # residual medido por el sensor antes de actualizar
            phi_residual_before_update = remove_piston(
                (phi_atm + phi_cmd_current) * telescope_pupil,
                telescope_pupil
            )

            z_est, _ = forward_pipe(
                telescope_pupil=telescope_pupil,
                phi=phi_residual_before_update
            )
            z_est = z_est.to(device=device, dtype=shared_precision.real)

            # ==========================================
            # CONTROL PI REAL
            # u_k = kp*e_k + I_k
            # I_k = I_{k-1} + ki*e_k
            # ==========================================
            u_integral = u_integral + loop_sign * ki * z_est

            if use_integrator_clamp:
                u_integral = clamp_integrator(u_integral, integrator_limit)

            u_command_new = u_integral + loop_sign * kp * z_est

            phi_cmd_new = zernike_compose_torch(
                zernike_phi_vector=u_command_new,
                zComposeMat=zComposeMat
            )

            phi_current = remove_piston(
                (phi_atm + phi_cmd_new) * telescope_pupil,
                telescope_pupil
            )

            psf_current = get_psf(telescope_pupil=telescope_pupil, phi=phi_current, fovPx=fovPx)
            _, I_current = forward_pipe(telescope_pupil=telescope_pupil, phi=phi_current)

            wfe_closed[n] = get_wfe_rms(phi_current.cpu(), telescope_pupil.cpu())[0]
            strehl_closed[n] = get_strehl_from_psf(psf_current, I_psf_ref_peak)[0]

        phi_transition_all[n] = phi_current.squeeze(0).cpu()
        psf_transition_all[n] = psf_current.squeeze(0)
        I_transition_all[n]   = I_current.squeeze(0).cpu()

        loop_pbar.set_postfix({
            "iter": n + 1,
            "mode": "CL" if n >= cl_sample else "OL",
            "strehl": f"{strehl_closed[n].item():.4f}",
            "wfe": f"{wfe_closed[n].item():.4f}",
        })

    results = {
        "psf_transition_all": psf_transition_all,
        "phi_transition_all": phi_transition_all,
        "I_transition_all": I_transition_all,
        "wfe_open": wfe_open,
        "wfe_closed": wfe_closed,
        "wfe_ideal": wfe_ideal,
        "strehl_open": strehl_open,
        "strehl_closed": strehl_closed,
        "strehl_ideal": strehl_ideal,
        "loop_closed_flag": loop_closed_flag,
        "cl_sample": cl_sample,
        "kp": kp,
        "ki": ki,
        "loop_sign": loop_sign,
        "model_info": model_info,
    }

    torch.save(results, os.path.join(output_model_test_path, "closed_loop_results.pt"))

    if save_artifacts:
        save_transition_gif_fast(
            tensor_all=psf_transition_all,
            loop_closed_flag=loop_closed_flag,
            out_path=os.path.join(output_model_test_path, "psf_open_to_closed_loop.gif"),
            cmap=psf_colormap,
            fps=15,
            use_log=False,
            range_min_max=True
        )

        save_transition_gif_fast(
            tensor_all=phi_transition_all,
            loop_closed_flag=loop_closed_flag,
            out_path=os.path.join(output_model_test_path, "phi_open_to_closed_loop.gif"),
            cmap=phase_colormap,
            fps=15,
            use_log=False,
            range_min_max=False
        )

        save_transition_gif_fast(
            tensor_all=I_transition_all,
            loop_closed_flag=loop_closed_flag,
            out_path=os.path.join(output_model_test_path, "I_propagated_open_to_closed_loop.gif"),
            cmap=propagation_colormap,
            fps=15,
            use_log=False,
            range_min_max=True
        )

        save_metric_plot(
            y_open=wfe_open,
            y_closed=wfe_closed,
            y_ideal=wfe_ideal,
            ylabel="WFE RMS [rad]",
            out_path=os.path.join(output_model_test_path, "wfe_plot.png"),
            Name=Name,
            cl_sample=cl_sample
        )

        save_metric_plot(
            y_open=strehl_open,
            y_closed=strehl_closed,
            y_ideal=strehl_ideal,
            ylabel="Strehl ratio",
            out_path=os.path.join(output_model_test_path, "strehl_plot.png"),
            Name=Name,
            cl_sample=cl_sample
        )

    return results


def main():
    args = parse_args()

    test_name = args.test_name
    device = args.device

    output_dir = os.path.join("./TEST/CL", test_name)
    os.makedirs(output_dir, exist_ok=True)

    if len(MODELS_TO_TEST) == 0:
        raise ValueError("MODELS_TO_TEST está vacío. Debes definir al menos un modelo.")

    bundles = []
    for model_info in MODELS_TO_TEST:
        bundle = load_model_bundle(model_info, device=device)
        bundles.append(bundle)

    ref_bundle = bundles[0]
    ref_telescope_cfg = ref_bundle["telescope_cfg"]
    ref_precision = ref_bundle["precision"]
    ref_atmosphere_cfg = ref_bundle["atmosphere_cfg"]
    ref_train_cfg = ref_bundle["train_cfg"]

    ref_resolution = ref_telescope_cfg["resolution"]
    ref_diameter = ref_telescope_cfg["diameter"]
    ref_n_modes = ref_atmosphere_cfg["n_modes"]
    ref_precision_name = ref_train_cfg["precision"]

    for model_info, bundle in zip(MODELS_TO_TEST, bundles):
        telescope_cfg = bundle["telescope_cfg"]
        atmosphere_cfg = bundle["atmosphere_cfg"]
        train_cfg = bundle["train_cfg"]

        if telescope_cfg["resolution"] != ref_resolution:
            raise ValueError(
                f"El modelo {model_info['Name']} no tiene la misma resolution. "
                f"Esperada {ref_resolution}, recibida {telescope_cfg['resolution']}."
            )

        if telescope_cfg["diameter"] != ref_diameter:
            raise ValueError(
                f"El modelo {model_info['Name']} no tiene el mismo telescope diameter. "
                f"Esperado {ref_diameter}, recibido {telescope_cfg['diameter']}."
            )

        if atmosphere_cfg["n_modes"] != ref_n_modes:
            raise ValueError(
                f"El modelo {model_info['Name']} no tiene el mismo n_modes. "
                f"Esperado {ref_n_modes}, recibido {atmosphere_cfg['n_modes']}."
            )

        if train_cfg["precision"] != ref_precision_name:
            raise ValueError(
                f"El modelo {model_info['Name']} no tiene la misma precision. "
                f"Esperada {ref_precision_name}, recibida {train_cfg['precision']}."
            )

    telescope_pupil = circular_pupil(
        n=ref_resolution,
        device=device,
        dtype=ref_precision.real
    )

    noise_pipe = build_noise_pipe()

    evolutive_phi = get_evolutive_atmosphere(
        out_dir=output_dir,
        n_samples=n_samples,
        telescope_resolution=ref_resolution,
        telescope_diameter=ref_diameter,
        r0=r0,
        windDirection=wind_direction,
        windSpeed=wind_speed,
        altitude=altitude,
        fractionalR0=fractional_r0,
        L0=L0,
        frame_rate=frame_rate,
        seed=seed,
        dtype=ref_precision.real,
        return_atm=True
    ).to(device=device) * telescope_pupil

    zDecomposeMat, zComposeMat = get_zernike(
        pupil=telescope_pupil.squeeze().cpu(),
        diameter=ref_diameter,
        nModes=ref_n_modes,
        type="torch"
    )
    zDecomposeMat = zDecomposeMat.to(device=device, dtype=ref_precision.real)
    zComposeMat   = zComposeMat.to(device=device, dtype=ref_precision.real)

    phi_ref = torch.zeros((1, 1, ref_resolution, ref_resolution), device=device, dtype=ref_precision.real)
    I_psf_ref = get_psf(
        telescope_pupil=telescope_pupil,
        phi=phi_ref,
        fovPx=ref_resolution * 4
    )
    I_psf_ref_peak = I_psf_ref.max().item()

    comparative_wfe = {}
    comparative_strehl = {}
    reference_wfe_open = None
    reference_wfe_ideal = None
    reference_strehl_open = None
    reference_strehl_ideal = None

    all_results = {}

    for model_info, bundle in zip(MODELS_TO_TEST, bundles):
        Name = model_info["Name"]
        output_model_test_path = os.path.join(output_dir, Name)

        results = run_closed_loop_single_model(
            model_info=model_info,
            bundle=bundle,
            evolutive_phi=evolutive_phi,
            telescope_pupil=telescope_pupil,
            zDecomposeMat=zDecomposeMat,
            zComposeMat=zComposeMat,
            output_model_test_path=output_model_test_path,
            I_psf_ref_peak=I_psf_ref_peak,
            noise_pipe=noise_pipe,
            device=device,
            shared_precision=ref_precision,
            save_artifacts=True
        )

        all_results[Name] = results
        comparative_wfe[Name] = results["wfe_closed"]
        comparative_strehl[Name] = results["strehl_closed"]

        if reference_wfe_open is None:
            reference_wfe_open = results["wfe_open"]
            reference_wfe_ideal = results["wfe_ideal"]
            reference_strehl_open = results["strehl_open"]
            reference_strehl_ideal = results["strehl_ideal"]

    save_comparative_plot(
        y_open=reference_wfe_open,
        y_ideal=reference_wfe_ideal,
        model_curves_dict=comparative_wfe,
        ylabel="WFE RMS [rad]",
        out_path=os.path.join(output_dir, "wfe_compare_all_models.png"),
        cl_sample=cl_sample
    )

    save_comparative_plot(
        y_open=reference_strehl_open,
        y_ideal=reference_strehl_ideal,
        model_curves_dict=comparative_strehl,
        ylabel="Strehl ratio",
        out_path=os.path.join(output_dir, "strehl_compare_all_models.png"),
        cl_sample=cl_sample
    )

    summary = {
        "test_name": test_name,
        "device": device,
        "shared_config": {
            "seed": seed,
            "n_samples": n_samples,
            "cl_sample": cl_sample,
            "kp": kp,
            "ki": ki,
            "noise_flag": noise_flag,
            "r0": r0,
            "wind_speed": wind_speed,
            "wind_direction": wind_direction,
            "altitude": altitude,
            "fractional_r0": fractional_r0,
            "L0": L0,
            "frame_rate": frame_rate,
            "loop_sign": loop_sign,
            "use_integrator_clamp": use_integrator_clamp,
            "integrator_limit": integrator_limit,
        },
        "models_to_test": MODELS_TO_TEST,
        "results_paths": {
            name: os.path.join(output_dir, name, "closed_loop_results.pt")
            for name in all_results.keys()
        }
    }
    torch.save(summary, os.path.join(output_dir, "comparison_summary.pt"))

    print("\nTest finished successfully.")
    print(f"General output folder: {output_dir}")
    print("Saved comparative plots:")
    print(f" - {os.path.join(output_dir, 'wfe_compare_all_models.png')}")
    print(f" - {os.path.join(output_dir, 'strehl_compare_all_models.png')}")


if __name__ == "__main__":
    main()