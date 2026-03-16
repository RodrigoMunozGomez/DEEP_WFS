import os
import glob
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset


def _resolve_dataset_file(root_dir: str, dataset_filename: Optional[str] = None) -> str:
    """
    Resuelve el archivo de dataset a cargar.

    Casos soportados:
      1) root_dir es directamente el archivo .pt/.pth
      2) root_dir es un directorio y dataset_filename existe dentro
      3) root_dir es un directorio y hay un único .pt/.pth de dataset
         (ignorando mode_std.pt y archivos auxiliares)
    """
    if os.path.isfile(root_dir):
        return root_dir

    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"No existe archivo/directorio: {root_dir}")

    if dataset_filename is not None:
        candidate = os.path.join(root_dir, dataset_filename)
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"No encontré {dataset_filename} en {root_dir}")

    # Buscar candidatos .pt/.pth dentro del directorio
    candidates = sorted(glob.glob(os.path.join(root_dir, "*.pt")))
    candidates += sorted(glob.glob(os.path.join(root_dir, "*.pth")))

    # Excluir archivos auxiliares obvios
    excluded_names = {
        "mode_std.pt",
        "mode_std.pth",
    }
    candidates = [fp for fp in candidates if os.path.basename(fp) not in excluded_names]

    if not candidates:
        raise FileNotFoundError(f"No encontré archivos .pt/.pth de dataset en {root_dir}")

    # Si hay uno solo, usarlo
    if len(candidates) == 1:
        return candidates[0]

    # Si hay varios, intentar detectar el correcto por sus claves
    valid = []
    for fp in candidates:
        try:
            obj = torch.load(fp, map_location="cpu")
            if isinstance(obj, dict) and ("phi" in obj or "X" in obj):
                valid.append(fp)
        except Exception:
            pass

    if len(valid) == 1:
        return valid[0]

    raise RuntimeError(
        f"No pude determinar un único archivo de dataset en {root_dir}. "
        f"Candidatos: {candidates}. "
        f"Pasa dataset_filename explícitamente."
    )


class InMemoryAtmosphereDataset(Dataset):
    """
    Carga un único archivo de dataset a RAM (CPU) una sola vez.

    Espera un dict con claves del nuevo generador:
      - phi:              [N,1,H,W]
      - zernike:          [N,M] o None
      - opcional: r0, pupil, phase_var, phase_var_ideal, meta

    Compatibilidad adicional:
      - también acepta "X" en vez de "phi"
    """
    def __init__(
        self,
        root_dir: str,
        dataset_filename: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        return_extra: bool = False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.return_extra = return_extra
        self.dataset_path = _resolve_dataset_file(root_dir, dataset_filename=dataset_filename)

        obj = torch.load(self.dataset_path, map_location="cpu")
        if not isinstance(obj, dict):
            raise TypeError(f"El archivo {self.dataset_path} no contiene un dict de dataset válido.")

        # Compatibilidad con posibles nombres de clave
        if "phi" in obj:
            phi = obj["phi"]
        elif "X" in obj:
            phi = obj["X"]
        else:
            raise KeyError(f"El dataset {self.dataset_path} no contiene ni 'phi' ni 'X'.")

        z = obj.get("zernike", None)
        r0 = obj.get("r0", None)
        pupil = obj.get("pupil", None)
        phase_var = obj.get("phase_var", None)
        phase_var_ideal = obj.get("phase_var_ideal", None)
        meta = obj.get("meta", None)

        if not torch.is_tensor(phi):
            phi = torch.as_tensor(phi)

        if phi.ndim != 4:
            raise ValueError(
                f"Se esperaba phi con forma [N,1,H,W]. Recibido: {tuple(phi.shape)}"
            )
        if phi.shape[1] != 1:
            raise ValueError(
                f"Se esperaba un solo canal en phi. Recibido phi.shape={tuple(phi.shape)}"
            )

        if z is None:
            raise ValueError(
                f"El dataset {self.dataset_path} no contiene 'zernike'. "
                f"Este loader espera targets de Zernike."
            )
        if not torch.is_tensor(z):
            z = torch.as_tensor(z)

        if z.ndim != 2:
            raise ValueError(
                f"Se esperaba zernike con forma [N,M]. Recibido: {tuple(z.shape)}"
            )

        if phi.shape[0] != z.shape[0]:
            raise ValueError(
                f"phi y zernike tienen distinto número de muestras: "
                f"{phi.shape[0]} vs {z.shape[0]}"
            )

        if dtype is not None:
            phi = phi.to(dtype=dtype)
            z = z.to(dtype=dtype)

            if r0 is not None:
                r0 = torch.as_tensor(r0).to(dtype=dtype)
            if pupil is not None:
                pupil = torch.as_tensor(pupil).to(dtype=dtype)
            if phase_var is not None:
                phase_var = torch.as_tensor(phase_var).to(dtype=dtype)
            if phase_var_ideal is not None:
                phase_var_ideal = torch.as_tensor(phase_var_ideal).to(dtype=dtype)
        else:
            if r0 is not None and not torch.is_tensor(r0):
                r0 = torch.as_tensor(r0)
            if pupil is not None and not torch.is_tensor(pupil):
                pupil = torch.as_tensor(pupil)
            if phase_var is not None and not torch.is_tensor(phase_var):
                phase_var = torch.as_tensor(phase_var)
            if phase_var_ideal is not None and not torch.is_tensor(phase_var_ideal):
                phase_var_ideal = torch.as_tensor(phase_var_ideal)

        self.phi = phi.contiguous()
        self.z = z.contiguous()

        self.r0 = r0.contiguous() if torch.is_tensor(r0) else None
        self.pupil = pupil.contiguous() if torch.is_tensor(pupil) else None
        self.phase_var = phase_var.contiguous() if torch.is_tensor(phase_var) else None
        self.phase_var_ideal = (
            phase_var_ideal.contiguous() if torch.is_tensor(phase_var_ideal) else None
        )
        self.meta = meta

        self.n_total = self.phi.shape[0]

    def __len__(self):
        return self.n_total

    def __getitem__(self, idx: int):
        # Mantener exactamente la misma salida base del loader antiguo:
        #   sin extras -> (phi, z)
        #   con extras -> (phi, z, r0, dr0_like)
        #
        # Como el nuevo dataset no tiene dr0, devolvemos phase_var como 4to elemento
        # si existe; en caso contrario None. Así no cambia el número de outputs.
        if not self.return_extra:
            return self.phi[idx], self.z[idx]

        r0_i = self.r0[idx] if self.r0 is not None else None
        extra4_i = self.phase_var[idx] if self.phase_var is not None else None

        return self.phi[idx], self.z[idx], r0_i, extra4_i


@torch.no_grad()
def compute_mode_std_from_subset(
    subset: Subset,
    chunk_size: int = 65536,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Calcula std por modo (M,) sobre un Subset de InMemoryAtmosphereDataset,
    sin iterar DataLoader.

    Devuelve tensor float32 en CPU.
    """
    ds = subset.dataset
    if not hasattr(subset, "indices"):
        raise TypeError("subset debe ser torch.utils.data.Subset (con .indices)")

    indices = subset.indices
    if len(indices) == 0:
        raise ValueError("Subset vacío: no puedo estimar std por modo")

    sum1 = None
    sum2 = None
    n = 0

    for s in range(0, len(indices), chunk_size):
        idx = torch.as_tensor(indices[s:s + chunk_size], dtype=torch.long)
        z = ds.z.index_select(0, idx).to(dtype=torch.float32)  # (B,M)

        if sum1 is None:
            M = z.shape[1]
            sum1 = torch.zeros(M, dtype=torch.float32)
            sum2 = torch.zeros(M, dtype=torch.float32)

        sum1 += z.sum(dim=0)
        sum2 += (z ** 2).sum(dim=0)
        n += z.shape[0]

    mean = sum1 / max(n, 1)
    var = (sum2 / max(n, 1)) - mean ** 2
    std = torch.sqrt(var.clamp_min(0.0) + eps)
    return std.cpu()


def maybe_save_mode_std(
    dataset_dir: str,
    train_subset: Subset,
    mode_std_filename: str = "mode_std.pt",
    overwrite: bool = False,
    chunk_size: int = 65536,
    eps: float = 1e-8,
):
    """
    Si no existe (o overwrite=True), calcula std por modo sobre train_subset y lo guarda en:
      <dataset_dir>/<mode_std_filename>

    Si dataset_dir es un archivo, guarda mode_std junto al archivo.
    """
    if os.path.isfile(dataset_dir):
        base_dir = os.path.dirname(dataset_dir) or "."
    else:
        base_dir = dataset_dir

    os.makedirs(base_dir, exist_ok=True)
    out_path = os.path.join(base_dir, mode_std_filename)

    if (not overwrite) and os.path.exists(out_path):
        return out_path

    mode_std = compute_mode_std_from_subset(train_subset, chunk_size=chunk_size, eps=eps)
    payload = {
        "mode_std": mode_std,
        "n_train": len(train_subset),
        "chunk_size": int(chunk_size),
        "eps": float(eps),
    }
    torch.save(payload, out_path)
    return out_path


def train_val_loader(
    dataset_dir: str,
    batch_size: int,
    train_frac: float = 0.8,
    seed: int = 1234,
    shuffle_train: bool = True,
    num_workers: int = 8,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
    dtype: Optional[torch.dtype] = None,
    return_extra: bool = False,

    # --- std por modo para whitening ---
    compute_and_save_mode_std: bool = False,
    mode_std_filename: str = "mode_std.pt",
    overwrite_mode_std: bool = False,
    mode_std_chunk_size: int = 65536,
    mode_std_eps: float = 1e-8,
    return_mode_std: bool = False,

    # --- nuevo: archivo único del dataset ---
    dataset_filename: Optional[str] = None,
):
    """
    Crea train/val DataLoader sobre un InMemoryAtmosphereDataset.

    Compatible con:
      - dataset_dir = ruta a directorio
      - dataset_dir = ruta directa al archivo .pt/.pth

    Output:
      - return_mode_std=False -> train_loader, val_loader
      - return_mode_std=True  -> train_loader, val_loader, mode_std
    """
    ds = InMemoryAtmosphereDataset(
        root_dir=dataset_dir,
        dataset_filename=dataset_filename,
        dtype=dtype,
        return_extra=return_extra,
    )

    n_total = len(ds)
    if n_total < 2:
        raise ValueError(f"El dataset debe tener al menos 2 muestras. Recibido: {n_total}")

    n_train = int(round(n_total * train_frac))
    n_train = min(max(n_train, 1), n_total - 1)
    n_val = n_total - n_train

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=gen)

    mode_std = None
    if compute_and_save_mode_std:
        out_path = maybe_save_mode_std(
            dataset_dir=dataset_dir,
            train_subset=train_ds,
            mode_std_filename=mode_std_filename,
            overwrite=overwrite_mode_std,
            chunk_size=mode_std_chunk_size,
            eps=mode_std_eps,
        )
        if return_mode_std:
            payload = torch.load(out_path, map_location="cpu")
            mode_std = payload["mode_std"]

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers and num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers and num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
        drop_last=False,
    )

    if return_mode_std:
        return train_loader, val_loader, mode_std
    return train_loader, val_loader