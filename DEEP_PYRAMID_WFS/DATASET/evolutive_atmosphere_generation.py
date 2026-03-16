import os
import json
from datetime import datetime

import numpy as np
import torch

from OOPAO.Source import Source
from OOPAO.Telescope import Telescope
from OOPAO.Atmosphere import Atmosphere


def _normalize_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _build_metadata_dict(
    n_samples,
    telescope_resolution,
    telescope_diameter,
    r0,
    L0,
    wavelength,
    frame_rate,
    windSpeed,
    windDirection,
    altitude,
    fractionalR0,
    seed,
    dtype,
    save_masked,
):
    return {
        "n_samples": int(n_samples),
        "telescope_resolution": int(telescope_resolution),
        "telescope_diameter_m": float(telescope_diameter),
        "r0_m": float(r0),
        "L0_m": float(L0),
        "wavelength_m": float(wavelength),
        "frame_rate_hz": float(frame_rate),
        "sampling_time_s": float(1 / frame_rate),
        "windSpeed_m_per_s": _normalize_value(windSpeed),
        "windDirection_deg": _normalize_value(windDirection),
        "altitude_m": _normalize_value(altitude),
        "fractionalR0": _normalize_value(fractionalR0),
        "seed": None if seed is None else int(seed),
        "dtype": str(dtype),
        "save_masked": bool(save_masked),
    }


def _metadata_matches(saved_metadata, target_metadata):
    keys_to_compare = [
        "n_samples",
        "telescope_resolution",
        "telescope_diameter_m",
        "r0_m",
        "L0_m",
        "wavelength_m",
        "frame_rate_hz",
        "sampling_time_s",
        "windSpeed_m_per_s",
        "windDirection_deg",
        "altitude_m",
        "fractionalR0",
        "seed",
        "dtype",
        "save_masked",
    ]

    for key in keys_to_compare:
        if key not in saved_metadata:
            return False
        if saved_metadata[key] != target_metadata[key]:
            return False
    return True


def _find_existing_atmosphere(out_dir, target_metadata):
    if not os.path.isdir(out_dir):
        return None

    for entry in os.listdir(out_dir):
        candidate_dir = os.path.join(out_dir, entry)
        if not os.path.isdir(candidate_dir):
            continue

        metadata_path = os.path.join(candidate_dir, "metadata.json")
        tensor_path = os.path.join(candidate_dir, "phi_evolutive.pt")

        if not (os.path.isfile(metadata_path) and os.path.isfile(tensor_path)):
            continue

        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                saved_metadata = json.load(f)
        except Exception:
            continue

        if _metadata_matches(saved_metadata, target_metadata):
            return {
                "save_dir": candidate_dir,
                "metadata_path": metadata_path,
                "tensor_path": tensor_path,
            }

    return None


def get_evolutive_atmosphere(
    out_dir="./",
    n_samples=500,
    # telescope
    telescope_resolution=128,
    telescope_diameter=3.0,
    # atmosphere
    r0=0.075,
    windSpeed=[5, 10],              # [m/s]
    windDirection=[0, 30],          # [deg]
    altitude=[10, 50],              # [m]
    fractionalR0=[0.3, 0.7],
    L0=25,
    wavelength=500e-9,              # [m]
    # camera / temporal sampling
    frame_rate=1000,                # [Hz]
    seed=None,
    dtype=torch.float32,
    return_atm=False,
    folder_name=None,
    save_masked=False,
):
    """
    Genera una secuencia evolutiva de pantallas de fase usando OOPAO y la guarda en disco.
    Si ya existe una atmósfera con los mismos parámetros en out_dir, la reutiliza.

    Retorna
    -------
    phi_evolutive : torch.Tensor, opcional
        Tensor de forma [n_samples, 1, N, N] si return_atm=True.
    """

    # -----------------------------
    # Validaciones básicas
    # -----------------------------
    if n_samples <= 0:
        raise ValueError("n_samples debe ser mayor que 0.")

    if telescope_resolution <= 0:
        raise ValueError("telescope_resolution debe ser mayor que 0.")

    if telescope_diameter <= 0:
        raise ValueError("telescope_diameter debe ser mayor que 0.")

    if frame_rate <= 0:
        raise ValueError("frame_rate debe ser mayor que 0.")

    if wavelength <= 0:
        raise ValueError("wavelength debe ser mayor que 0.")

    if len(windSpeed) != len(windDirection) or len(windSpeed) != len(altitude) or len(windSpeed) != len(fractionalR0):
        raise ValueError(
            "windSpeed, windDirection, altitude y fractionalR0 deben tener el mismo largo."
        )

    if not np.isclose(np.sum(fractionalR0), 1.0, atol=1e-6):
        raise ValueError("fractionalR0 debe sumar 1.")

    # -----------------------------
    # Metadata objetivo para buscar coincidencias
    # -----------------------------
    target_metadata = _build_metadata_dict(
        n_samples=n_samples,
        telescope_resolution=telescope_resolution,
        telescope_diameter=telescope_diameter,
        r0=r0,
        L0=L0,
        wavelength=wavelength,
        frame_rate=frame_rate,
        windSpeed=windSpeed,
        windDirection=windDirection,
        altitude=altitude,
        fractionalR0=fractionalR0,
        seed=seed,
        dtype=dtype,
        save_masked=save_masked,
    )

    # -----------------------------
    # Buscar si ya existe
    # -----------------------------
    existing = _find_existing_atmosphere(out_dir, target_metadata)

    if existing is not None:
        if return_atm:
            return torch.load(existing["tensor_path"], map_location="cpu")
        return

    # -----------------------------
    # Semilla
    # -----------------------------
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    # -----------------------------
    # Crear carpeta de guardado
    # -----------------------------
    if folder_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"evolutive_atmosphere_ns{n_samples}_res{telescope_resolution}_{timestamp}"

    save_dir = os.path.join(out_dir, folder_name)
    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------
    # Inicialización OOPAO
    # -----------------------------
    ngs = Source(optBand="V", magnitude=1)

    tel = Telescope(
        resolution=telescope_resolution,
        diameter=telescope_diameter,
        samplingTime=1 / frame_rate
    )

    ngs * tel

    atm = Atmosphere(
        tel,
        r0=r0,
        L0=L0,
        windSpeed=windSpeed,
        windDirection=windDirection,
        altitude=altitude,
        fractionalR0=fractionalR0
    )

    atm.initializeAtmosphere(tel)
    tel + atm
    atm.generateNewPhaseScreen(seed=seed)

    # Pupila del telescopio, por si quieres enmascarar
    pupil = None
    if hasattr(tel, "pupil"):
        pupil = torch.from_numpy(np.array(tel.pupil)).to(dtype=dtype)

    # -----------------------------
    # Tensor de salida
    # -----------------------------
    phi_evolutive = torch.zeros(
        (n_samples, 1, telescope_resolution, telescope_resolution),
        dtype=dtype
    )

    # -----------------------------
    # Generación evolutiva
    # -----------------------------
    for sample in range(n_samples):
        phi = 2 * np.pi * atm.OPD / wavelength
        phi = torch.from_numpy(np.array(phi)).to(dtype=dtype)

        if save_masked and pupil is not None:
            phi = phi * pupil

        phi_evolutive[sample, 0, ...] = phi

        if sample < n_samples - 1:
            if hasattr(atm, "update"):
                atm.update()
            elif hasattr(atm, "updateAtmosphere"):
                atm.updateAtmosphere()
            else:
                raise AttributeError(
                    "No se encontró un método para evolucionar la atmósfera. "
                    "Revisa si tu versión de OOPAO usa 'update()' o 'updateAtmosphere()'."
                )

    # -----------------------------
    # Guardar tensor
    # -----------------------------
    tensor_path = os.path.join(save_dir, "phi_evolutive.pt")
    torch.save(phi_evolutive, tensor_path)

    # -----------------------------
    # Guardar metadata
    # -----------------------------
    metadata = dict(target_metadata)
    metadata.update({
        "tensor_shape": list(phi_evolutive.shape),
        "saved_tensor": "phi_evolutive.pt",
        "created_at": datetime.now().isoformat(),
    })

    metadata_path = os.path.join(save_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    if return_atm:
        return phi_evolutive