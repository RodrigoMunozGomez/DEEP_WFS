import os, glob
import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset

class InMemoryAtmosphereDataset(Dataset):
    """
    Carga TODOS los shards atm_part*.pt a RAM (CPU) una sola vez.
    Luego __getitem__ es instantáneo.

    Espera cada shard: dict con claves:
      - phi:     [S,1,N,N]
      - zernike: [S,nModes]
      - opcional: r0, dr0
    """
    def __init__(
        self,
        root_dir: str,
        pattern: str = "atm_part*.pt",
        dtype: torch.dtype | None = None,   # si quieres forzar dtype (opcional)
        return_extra: bool = False,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.return_extra = return_extra

        files = sorted(glob.glob(os.path.join(root_dir, pattern)))
        if not files:
            raise FileNotFoundError(f"No encontré shards {pattern} en {root_dir}")

        phi_list, z_list = [], []
        r0_list, dr0_list = [], []
        has_r0 = has_dr0 = True

        for fp in files:
            obj = torch.load(fp, map_location="cpu")

            phi = obj["phi"]         # [S,1,N,N]
            z   = obj["zernike"]     # [S,nModes]

            if dtype is not None:
                phi = phi.to(dtype=dtype)
                z   = z.to(dtype=dtype)

            phi_list.append(phi.contiguous())
            z_list.append(z.contiguous())

            if self.return_extra:
                if "r0" in obj:
                    r0 = obj["r0"]
                    if dtype is not None: r0 = r0.to(dtype=dtype)
                    r0_list.append(r0.contiguous())
                else:
                    has_r0 = False

                if "dr0" in obj:
                    dr0 = obj["dr0"]
                    if dtype is not None: dr0 = dr0.to(dtype=dtype)
                    dr0_list.append(dr0.contiguous())
                else:
                    has_dr0 = False

        # concatenar -> un único tensor grande en RAM
        self.phi = torch.cat(phi_list, dim=0)   # [Ntotal,1,N,N]
        self.z   = torch.cat(z_list, dim=0)     # [Ntotal,nModes]

        if self.return_extra:
            self.r0  = torch.cat(r0_list, dim=0)  if has_r0  else None
            self.dr0 = torch.cat(dr0_list, dim=0) if has_dr0 else None
        else:
            self.r0 = None
            self.dr0 = None

        # sanity
        assert self.phi.shape[0] == self.z.shape[0]
        self.n_total = self.phi.shape[0]

    def __len__(self):
        return self.n_total

    def __getitem__(self, idx: int):
        if not self.return_extra:
            return self.phi[idx], self.z[idx]
        return self.phi[idx], self.z[idx], self.r0[idx] if self.r0 is not None else None, self.dr0[idx] if self.dr0 is not None else None


@torch.no_grad()
def compute_mode_std_from_subset(
    subset: Subset,
    chunk_size: int = 65536,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Calcula std por modo (M,) sobre un Subset de InMemoryAtmosphereDataset,
    sin iterar DataLoader (más rápido y sin pin_memory/workers).

    Devuelve tensor float32 en CPU.
    """
    ds = subset.dataset
    if not hasattr(subset, "indices"):
        raise TypeError("subset debe ser torch.utils.data.Subset (con .indices)")

    indices = subset.indices
    if len(indices) == 0:
        raise ValueError("Subset vacío: no puedo estimar std por modo")

    # stats en float32 para estabilidad numérica
    sum1 = None
    sum2 = None
    n = 0

    # z está en CPU RAM; indexar en chunks evita copias enormes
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

    Guarda un dict con:
      - mode_std: Tensor (M,) float32 CPU
      - n_train: int
      - chunk_size: int
      - eps: float
    """
    os.makedirs(dataset_dir, exist_ok=True)
    out_path = os.path.join(dataset_dir, mode_std_filename)

    if (not overwrite) and os.path.exists(out_path):
        return out_path  # ya existe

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
    num_workers: int = 8,             # súbelo según tu CPU
    pin_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,         # workers pre-cargan batches
    dtype: torch.dtype | None = None, # si quieres forzar dtype en RAM
    return_extra: bool = False,

    # --- NUEVO: std por modo para whitening ---
    compute_and_save_mode_std: bool = False,
    mode_std_filename: str = "mode_std.pt",
    overwrite_mode_std: bool = False,
    mode_std_chunk_size: int = 65536,
    mode_std_eps: float = 1e-8,
    return_mode_std: bool = False,
):
    """
    Crea train/val DataLoader sobre un InMemoryAtmosphereDataset.

    Si compute_and_save_mode_std=True:
      - calcula std por modo (solo sobre TRAIN split) y lo guarda en:
        <dataset_dir>/<mode_std_filename>
      - (opcional) si return_mode_std=True también lo retorna como Tensor (M,) float32 CPU.
    """
    ds = InMemoryAtmosphereDataset(
        root_dir=dataset_dir,
        dtype=dtype,
        return_extra=return_extra,
    )

    n_total = len(ds)
    n_train = int(round(n_total * train_frac))
    n_train = min(max(n_train, 1), n_total - 1)
    n_val = n_total - n_train

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=gen)

    # --- (opcional) compute + save std por modo ---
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
