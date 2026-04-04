def forward_pipe(telescope_pupil = telescope_pupil, phi = None):
    I_full, I_crop = WFS.propagate(pupil=telescope_pupil, phi = phi, return_both=True)
    if noise_flag:
        I_full = noise_pipe(I_full)
        I_crop = noise_pipe(I_crop)
    I_full = norm_I(I_full, norm=train_cfg["norm_type"])
    I_crop = norm_I(I_crop, norm=train_cfg["norm_type"])
    with torch.no_grad():
        zEst = NN(I_crop).detach()
    return zEst.cpu(),I_full.cpu()

def get_psf(telescope_pupil = telescope_pupil, phi = None):
    fovPx = telescope_cfg["resolution"]*4
    phi_phasor = telescope_pupil * torch.exp(1j*phi)
    phi_phasor_padded = pad2size(phi_phasor,(fovPx,fovPx))
    psf = torch.fft.fftshift(torch.fft.fft2(phi_phasor_padded),dim=(-2,-1))
    I_psf = torch.abs(psf)**2
    return I_psf.cpu()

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
    """
    x: [N,1,H,W]
    devuelve:
        x_vis: numpy [N,H,W]
        vmin, vmax
    """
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
    """
    tensor_all: [N,1,H,W]
    GIF rápido, sin matplotlib frame a frame.
    Todos los frames quedan con tamaño fijo.
    """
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
    plt.axvline(cl_sample, linestyle="--", linewidth=1.2, color="k", alpha=0.7, label="Loop closes")
    plt.xlabel("Sample")
    plt.ylabel(ylabel)
    plt.title(f"{Name} | {ylabel}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()