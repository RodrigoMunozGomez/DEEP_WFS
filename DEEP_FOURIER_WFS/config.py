# =========================
# USER EDITABLE PARAMETERS
# =========================

# SOURCE PARAMETERS
SOURCE_WAVELENTH = 635e-9
SOURCE_PIXEL_PITCH = 3.74e-6

# TELESCOPE PARAMETERS
TELESCOPE_DIAMETER = 3.0
TELESCOPE_RESOLUTION = 128  # px
SAMP = 5


# FOURIER ZERNIKE PARAMETERS
WFS_RETURN_TYPE = "pupils" # or "full_frame"
WFS_FILTER_RATIO = 1.0
WFS_MASK_LR = 7.5e-2
WFS_CROP_POS_NOISE = 0
WFS_CROP_SIZE_NOISE = 0
WFS_OFFSET = 0
WFS_PUPIL_CROP_RATIO = 1.25
WFS_UPDATE_EVERY = 1
WFS_LAMBDA_ROI = 2
WFS_LAMBDA_LAP = 2.5e-4

# NEURONAL NETWORK PARAMETERS
MODEL = "GcVit"
WTS = None  # path o None
NN_RESOLUTION = 128

# ATMOSPHERE PARAMETERS (per-stage -> lists)
ATMOSPHERE_DR0_RANGE = [[10, 70]]  # list of [min,max] per stage
ATMOSPHERE_SAMPLES = [50000]        # list per stage
ATMOSPHERE_l0 = [0.001]             # list per stage
ATMOSPHERE_MODES = 209               # fixed (make it a list if you want per-stage)
ATMOSPHERE_L0 = [25]                # list per stage
ATMOSPHERE_ZERNIKE_ONLY_PERCENTAJE = 15 # %

# TRAIN PARAMETERS (per-stage -> lists)
PRECISION = "single"                # can be a string or a list

# Dataset normalization (tu normalización del dataset, NO es lo mismo que whitening por modo)
NORM_TYPE = ["zscore"]              # list per stage: "zscore", "minmax", "none"

# ---- COEF LOSS PARAMETERS (per-stage -> lists) ----
# LOSS_TYPE = métrica base sobre coef (coef loss)
LOSS_TYPE = ["std"]                # list per stage: "rmse", "mse", "mae", "huber"

# Whitening/normalización por modo (para atmósfera: modos altos tienen menor potencia)
LOSS_MODE_NORM = ["none"]           # list per stage: "none" o "whiten"
LOSS_MODE_POWER = [1.0]             # list per stage: típico 1.0 (suave) o 2.0 (agresivo)

# NUEVO: epsilon para estabilidad numérica (por etapa)
LOSS_EPS = [1e-8]                   # list per stage (ej: [1e-8, 1e-8, 1e-12])

# Guardado de std por modo (se calcula sobre el TRAIN split y se guarda en la carpeta del dataset)
MODE_STD_FILENAME = "mode_std.pt"   # archivo dentro de dataset_dir
SAVE_MODE_STD_IF_WHITEN = True      # si en una etapa usas "whiten", el pipeline debe guardar mode_std
OVERWRITE_MODE_STD = False          # recalcula aunque exista

# ---- Training loop ----
TRAIN_FRAC = [0.8]                  # list per stage
BATCH_SIZE = [20]                   # list per stage
EPOCHS = [150]                      # IMPORTANT: list if you want multiple stages
LR = [2.5e-4]                         # optional per stage (e.g. [1e-3, 3e-4, 1e-4])
CL_ITER = [2]
NOISE = True
ENABLE_NOISE_EPOCH = 0

# =========================
# CONFIG OBJECTS (DO NOT EDIT)
# =========================

from dataclasses import dataclass, asdict
from typing import Literal, Optional, List, Tuple, Any
import os
import json
from datetime import datetime
from pathlib import Path


# ---------------- Base (fixed) ----------------
@dataclass(frozen=True)
class SourceCfg:
    wavelength: float = 635e-9
    pixel_pitch: float = 3.74e-6


@dataclass(frozen=True)
class TelescopeCfg:
    diameter: float = 3.0
    resolution: int = 128
    samp: int = 2

@dataclass(frozen=True)
class wfsCfg:
    return_type : Literal["pupils", "full_frame"] = "pupils"
    mask_lr : float = None
    crop_pos_noise : int = 0
    crop_size_noise : int = 0
    offset : int = 0
    pupil_crop_ratio : float = 1.0 # only pupil
    update_every: int = 1   # cada cuantas epocas se entrena la mascara
    lambda_roi: float = 2.0 # fuerza para limitar el DE a roi. 
    lambda_lap: float = 2.5e-4 # suavidad DE.
@dataclass(frozen=True)
class ModelCfg:
    name: str = "GcVit"
    weights: Optional[str] = None
    resolution: int = 128


# ---------------- Stage (variable) ----------------
LossType = Literal["rmse", "mse", "mae", "huber","var"]
NormType = Literal["zscore", "minmax", "none"]
PrecisionType = Literal["single", "double"]
LossModeNorm = Literal["none", "whiten"]


@dataclass(frozen=True)
class AtmosphereStageCfg:
    dr0_range: Tuple[float, float] = (10.0, 100.0)
    n_samples: int = 10000
    l0: float = 0.001
    n_modes: int = 68
    L0: float = 25.0
    zernike_only_percentage: float = 10


@dataclass(frozen=True)
class CoefLossCfg:
    """
    Config SOLO para la loss por coeficientes.
    - metric: mse/rmse/mae/huber
    - mode_norm: none/whiten (whitening por modo usando mode_std)
    - mode_power: divide por std**mode_power
    - eps: epsilon numérico para estabilidad (sqrt/divisiones)
    """
    metric: LossType = "rmse"
    mode_norm: LossModeNorm = "none"
    mode_power: float = 1.0
    eps: float = 1e-8

    # Cómo/qué guardar para whitening (se usa en el pipeline + dataset_loader)
    mode_std_filename: str = "mode_std.pt"
    save_mode_std_if_whiten: bool = True
    overwrite_mode_std: bool = False


@dataclass(frozen=True)
class TrainStageCfg:
    precision: PrecisionType = "single"
    norm_type: NormType = "zscore"

    # loss por coef (con whitening opcional)
    coef_loss: CoefLossCfg = CoefLossCfg()

    train_frac: float = 0.8
    batch_size: int = 10
    epochs: int = 100
    lr: Optional[float] = None
    cl_iter: int = 2
    noise: bool = False
    enable_noise: bool = 1000


@dataclass(frozen=True)
class StageCfg:
    atmosphere: AtmosphereStageCfg
    train: TrainStageCfg


@dataclass(frozen=True)
class ExperimentCfg:
    source: SourceCfg = SourceCfg()
    telescope: TelescopeCfg = TelescopeCfg()
    wfs: wfsCfg = wfsCfg()
    model: ModelCfg = ModelCfg()
    stages: List[StageCfg] = None

# =========================
# Helpers: lists -> stages
# =========================
def _as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else [x]


def _broadcast(x: Any, n: int, name: str) -> List[Any]:
    x = _as_list(x)
    if len(x) == 1:
        return x * n
    if len(x) != n:
        raise ValueError(f"{name} tiene largo {len(x)} y se esperaban {n} etapas.")
    return x


def _infer_num_stages() -> int:
    """
    Number of stages is defined by EPOCHS.
    If EPOCHS is an int, assumes 1 stage.
    """
    return len(_as_list(EPOCHS))


def _build_stages() -> List[StageCfg]:
    n = _infer_num_stages()

    # Atmosphere per-stage
    dr0s = _broadcast(ATMOSPHERE_DR0_RANGE, n, "ATMOSPHERE_DR0_RANGE")
    ns   = _broadcast(ATMOSPHERE_SAMPLES,   n, "ATMOSPHERE_SAMPLES")
    l0s  = _broadcast(ATMOSPHERE_l0,        n, "ATMOSPHERE_l0")
    L0s  = _broadcast(ATMOSPHERE_L0,        n, "ATMOSPHERE_L0")

    # Train per-stage
    prec  = _broadcast(PRECISION,      n, "PRECISION")
    norm  = _broadcast(NORM_TYPE,      n, "NORM_TYPE")

    # Loss per-stage (coef)
    loss_metric = _broadcast(LOSS_TYPE,       n, "LOSS_TYPE")
    loss_mnorm  = _broadcast(LOSS_MODE_NORM,  n, "LOSS_MODE_NORM")
    loss_pow    = _broadcast(LOSS_MODE_POWER, n, "LOSS_MODE_POWER")
    loss_eps    = _broadcast(LOSS_EPS,        n, "LOSS_EPS")

    frac = _broadcast(TRAIN_FRAC, n, "TRAIN_FRAC")
    bs   = _broadcast(BATCH_SIZE, n, "BATCH_SIZE")
    ep   = _broadcast(EPOCHS,     n, "EPOCHS")
    lr   = _broadcast(LR,         n, "LR")
    cl_i = _broadcast(CL_ITER,   n,  "CL_ITER")
    noise = _broadcast(NOISE, n, "NOISE")
    enable_noise =  _broadcast(ENABLE_NOISE_EPOCH, n, "ENABLE_NOISE_EP")

    stages: List[StageCfg] = []
    for i in range(n):
        dr0_min, dr0_max = dr0s[i]
        atmosphere = AtmosphereStageCfg(
            dr0_range=(float(dr0_min), float(dr0_max)),
            n_samples=int(ns[i]),
            l0=float(l0s[i]),
            n_modes=int(ATMOSPHERE_MODES),
            L0=float(L0s[i]),
            zernike_only_percentage=float(ATMOSPHERE_ZERNIKE_ONLY_PERCENTAJE)
        )

        coef_loss = CoefLossCfg(
            metric=loss_metric[i],
            mode_norm=loss_mnorm[i],
            mode_power=float(loss_pow[i]),
            eps=float(loss_eps[i]),
            mode_std_filename=MODE_STD_FILENAME,
            save_mode_std_if_whiten=bool(SAVE_MODE_STD_IF_WHITEN),
            overwrite_mode_std=bool(OVERWRITE_MODE_STD),
        )

        train = TrainStageCfg(
            precision=prec[i],
            norm_type=norm[i],
            coef_loss=coef_loss,
            train_frac=float(frac[i]),
            batch_size=int(bs[i]),
            epochs=int(ep[i]),
            lr=None if lr[i] is None else float(lr[i]),
            cl_iter=int(cl_i[i]),
            noise = bool(noise[i]),
            enable_noise = int(enable_noise[i])
        )

        stages.append(StageCfg(atmosphere=atmosphere, train=train))

    return stages


# =========================
# Public API
# =========================
def get_config() -> ExperimentCfg:
    stages = _build_stages()

    return ExperimentCfg(
        source=SourceCfg(wavelength=SOURCE_WAVELENTH, pixel_pitch=SOURCE_PIXEL_PITCH),
        telescope=TelescopeCfg(diameter=TELESCOPE_DIAMETER, resolution=TELESCOPE_RESOLUTION, samp=SAMP),
        wfs=wfsCfg(return_type = WFS_RETURN_TYPE,  mask_lr=WFS_MASK_LR, crop_pos_noise=WFS_CROP_POS_NOISE, crop_size_noise=WFS_CROP_SIZE_NOISE,offset=WFS_OFFSET,pupil_crop_ratio=WFS_PUPIL_CROP_RATIO,
                   lambda_roi = WFS_LAMBDA_ROI, update_every = WFS_UPDATE_EVERY, lambda_lap = WFS_LAMBDA_LAP),
        model=ModelCfg(name=MODEL, weights=WTS,resolution=NN_RESOLUTION),
        stages=stages,
    )


def save_run_info(
    cfg: ExperimentCfg,
    out_dir: str = "runs",
    run_name: Optional[str] = None,
    save_json: bool = True,
) -> str:
    """
    Save a human-readable TXT and (optionally) a JSON with:
    - full config
    - basic run metadata (timestamp, pid, cwd, python executable)

    Returns:
        Path to the generated TXT file.
    """
    pid = os.getpid()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = run_name or f"run_{ts}_pid{pid}"

    run_path = Path(out_dir) / run_name
    run_path.mkdir(parents=True, exist_ok=True)

    meta = {
        "timestamp": ts,
        "pid": pid,
        "cwd": str(Path.cwd()),
        "python": os.sys.executable,
    }

    cfg_dict = asdict(cfg)

    # TXT (human)
    txt_path = run_path / "run_info.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("=== RUN INFO ===\n")
        for k, v in meta.items():
            f.write(f"{k}: {v}\n")

        f.write("\n=== CONFIG (BASE) ===\n")
        f.write(f"source: {cfg.source}\n")
        f.write(f"telescope: {cfg.telescope}\n")
        f.write(f"wfs: {cfg.wfs}\n")
        f.write(f"model: {cfg.model}\n")

        f.write("\n=== CONFIG (STAGES) ===\n")
        for i, st in enumerate(cfg.stages, 1):
            f.write(f"\n--- Stage {i} ---\n")
            f.write(f"atmosphere: {st.atmosphere}\n")
            f.write(f"train: {st.train}\n")
            f.write(f"coef_loss: {st.train.coef_loss}\n")

    # JSON (machine)
    if save_json:
        json_path = run_path / "config.json"
        payload = {"meta": meta, "config": cfg_dict}
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return str(txt_path)
