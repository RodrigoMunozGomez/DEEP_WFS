import torch
import math
import numpy as np
from scipy import linalg
from scipy.special import kv, gamma
import torch.nn.functional as F

# === Von Kármán Phase Screen Generator ===
class VonKarmanPhaseScreenGenerator:
    def __init__(self, N=128, D_tel=3.0, r0=0.1, L0=25, l0=0.001,pupil_mask=None, wavelength=None, batch_size=1, device='cuda', seed=None):
        self.device = device
        self.N = N
        self.D_tel = D_tel
        self.r0 = r0
        self.L0 = L0
        self.l0 = l0
        self.wavelength = wavelength
        self.batch_size = batch_size
        self.seed = seed
        self.pupil_mask = pupil_mask.to(device) if pupil_mask is not None else None
        self._build_grids()

    def _build_grids(self):
        N = self.N
        self.delta = self.D_tel / N
        self.D = N * self.delta

        del_f = 1.0 / (N * self.delta)
        fx = torch.linspace(-N / 2, N / 2 - 1, N, device=self.device) * del_f
        self.fx, self.fy = torch.meshgrid(fx, fx, indexing='xy')
        self.f = torch.sqrt(self.fx**2 + self.fy**2)

        coords = torch.linspace(-self.D / 2, self.D / 2 - self.delta, N, device=self.device)
        x, y = torch.meshgrid(coords, coords, indexing='xy')
        self.x = x.unsqueeze(0).expand(self.batch_size, -1, -1)
        self.y = y.unsqueeze(0).expand(self.batch_size, -1, -1)

    def update_parameters(self, r0=None, L0=None, l0=None, D_tel=None, batch_size=None, pupil_mask=None):
        if r0 is not None: self.r0 = r0
        if L0 is not None: self.L0 = L0
        if l0 is not None: self.l0 = l0
        if D_tel is not None: self.D_tel = D_tel
        if batch_size is not None: self.batch_size = batch_size
        if pupil_mask is not None: self.pupil_mask = pupil_mask.to(self.device)
        self._build_grids()

    def _apply_pupil_mask(self, phs_tensor):
        if self.pupil_mask is not None:
            return phs_tensor * self.pupil_mask
        return phs_tensor

    def _ifft2_batch(self, G, delta_f):
        N = G.shape[-1]
        return torch.fft.ifft2(torch.fft.fftshift(G, dim=(-2, -1)), dim=(-2, -1)) * (N * delta_f) ** 2

    def generate_random_phase(self):
        N = self.N
        r0, L0, l0 = self.r0, self.L0, self.l0
        del_f = 1.0 / (N * self.delta)

        fm = 5.92 / l0 / (2 * math.pi)
        f0 = 1.0 / L0

        PSD_phi = (0.023 * r0 ** (-5. / 3.) *
                   torch.exp(-(self.f / fm) ** 2) /
                   ((self.f ** 2 + f0 ** 2) ** (11. / 6.)))
        PSD_phi[N//2, N//2] = 0
        PSD_phi = PSD_phi.expand(self.batch_size, -1, -1)

        if self.seed is not None:
            torch.manual_seed(self.seed)

        cn = (torch.randn((self.batch_size, N, N), device=self.device) +
              1j * torch.randn((self.batch_size, N, N), device=self.device)) * torch.sqrt(PSD_phi) * del_f

        phs = self._ifft2_batch(cn, 1).real
        if self.wavelength is not None:
            phs = phs * (self.wavelength * 1e9) / (2 * math.pi)

        return self._apply_pupil_mask(phs.unsqueeze(1))

    def generate_subharmonic_phase(self):
        N = self.N
        phs_lo = torch.zeros((self.batch_size, N, N), dtype=torch.cfloat, device=self.device)

        for p in range(1, 4):
            del_f = 1.0 / (3 ** p * self.D)
            base = torch.tensor([-1, 0, 1], device=self.device) * del_f
            fx, fy = torch.meshgrid(base, base, indexing='xy')
            f = torch.sqrt(fx ** 2 + fy ** 2)

            fm = 5.92 / self.l0 / (2 * math.pi)
            f0 = 1.0 / self.L0

            PSD_phi = (0.023 * self.r0 ** (-5. / 3.) *
                       torch.exp(-(f / fm) ** 2) /
                       ((f ** 2 + f0 ** 2) ** (11. / 6.)))
            PSD_phi[1, 1] = 0

            cn = (torch.randn((self.batch_size, 3, 3), device=self.device) +
                  1j * torch.randn((self.batch_size, 3, 3), device=self.device)) * torch.sqrt(PSD_phi)[None, :, :] * del_f

            for i in range(3):
                for j in range(3):
                    phase = 2 * math.pi * (fx[i, j] * self.x + fy[i, j] * self.y)
                    phs_lo += cn[:, i, j].unsqueeze(-1).unsqueeze(-1) * torch.exp(1j * phase)

        phs_lo = phs_lo.real - phs_lo.real.mean(dim=(1, 2), keepdim=True)

        if self.wavelength is not None:
            phs_lo = phs_lo * (self.wavelength * 1e9) / (2 * math.pi)

        return self._apply_pupil_mask(phs_lo.unsqueeze(1))

    def generate_total_phase(self,alpha=0.6,beta=0.4):
        phs_hi = self.generate_random_phase()
        phs_lo = self.generate_subharmonic_phase()
        return (phs_hi*alpha + phs_lo*beta)