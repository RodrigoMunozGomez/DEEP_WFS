import torch
import numpy as np
from GENERAL_FUNCTIONS.functions_torch import *
from PYRAMID.functions_pyr_torch import *
import torch.nn.functional as F
from PYRAMID.camera_WFS_noise import *

class Pyramid:
    def __init__(
            self,
            nHeads = 4,
            alpha = 2.4,
            crop_mode = "pupils",
            pyr_px = None,
            wavelength = 635e-9,
            pixel_pitch = 3.74e-6,
            pupil_px = 256,
            samp = 4,
            device = "cpu",
            precision = None,
            noise_flag = True
            ):
        self.nHeads = nHeads
        self.alpha = alpha
        self.crop_mode = crop_mode
        self.wavelength = wavelength
        self.pixel_pitch = pixel_pitch
        self.pupil_px = pupil_px
        self.samp = samp
        self.device = device
        self.precision = precision
        self.noise_flag = noise_flag
        self.pyr_px = (self.samp * self.pupil_px) if pyr_px is None else pyr_px
        self.pupil = circular_pupil(pupil_px,device=self.device).unsqueeze(0).unsqueeze(0)
        self.pyramid_mask = fourier_geometry(alpha=self.alpha, 
                                             nhead=self.nHeads, 
                                             nPx = self.samp * self.pupil_px * 2,
                                             wvl = self.wavelength * 1e9,
                                             ps = self.pixel_pitch * 1e9,
                                             precision = self.precision,
                                             device = self.device
                                             )
        
        self.coords = predict_pupil_centers_m(alpha_deg=alpha, fovPx=2*self.samp*self.pupil_px, ps_m=self.pixel_pitch,wvl_m=self.wavelength,nhead=self.nHeads)
        self.offset = 0
        self.jitter = 0

        self.noise_pipe = NoisePipeline(steps=[
            (gaussian_blur2d, {"sigma_px": 0.4, "ksize": 7}),   # leve (ajusta 0.2–0.8)
            (pixel_response_box, {"ksize": 3}),

            # Aquí tratamos "electrons" como "cuentas analógicas" en DN-units antes del ADC,
            # porque estás comparando contra un frame uint8.
            (to_expected_electrons_from_unit, {"peak_e": 145.0}),   # ~max 145 por sobre bg
            (add_background_e, {"bg_e": 0.9}),                      # bg encima del bias

            (shot_noise_poisson, {}),
            (read_noise_e, {"sigma_e": 0.7}),                       # ~1 DN RMS

            (clip_full_well_e, {"full_well_e": 255.0}),
            (electrons_to_dn, {"gain_e_per_dn": 1.0}),              # identidad en este modelo DN
            (add_bias_dn, {"bias_dn": 7.0}),
            (quantize_by_mode, {"mode": "Mono8", "use_ste": False}),
        ])

        self.piston = self.propagate(pupil=self.pupil, phi = self.pupil)

    def propagate(self, pupil, phi, full_frame = False):
        phi = pupil * torch.exp(1j*phi)
        phi = pad2size(phi, (self.pupil_px*self.samp * 2,self.pupil_px*self.samp * 2))
        psf = torch.fft.fftshift(torch.fft.fft2(phi,dim=(-2,-1)), dim=(-2,-1)) * self.pyramid_mask
        fourier_filter_prop = torch.abs(torch.fft.fft2(psf))**2
        if self.noise_flag is True :
            fourier_filter_prop = self.noise_pipe(fourier_filter_prop)

        if (self.crop_mode == "pupils") and (full_frame is False):
            return self.crop_pyr(fourier_filter_prop)
        else:
            return fourier_filter_prop
    
    def crop_pyr(self,intensity: torch.Tensor) -> torch.Tensor:
        B,C, H, W = intensity.shape
        N = self.coords.shape[0]
        half = self.pupil_px // 2 + self.offset
        M = 2 * half  # si pupil_nPx es par, M coincide con pupil_nPx + 2*offset
        intensity_pad = F.pad(intensity, (half, half, half, half), mode="constant", value=0.0)
        crops = torch.empty((B, N, M, M), device=intensity.device, dtype=intensity.dtype)
        for n in range(N):
            # jitter entero
            if self.jitter > 0:
                dx = int(torch.randint(-self.jitter, self.jitter + 1, (1,), device=intensity.device).item())
                dy = int(torch.randint(-self.jitter, self.jitter + 1, (1,), device=intensity.device).item())
            else:
                dx = 0
                dy = 0
            # coords (x,y) como tu snippet
            x = int(self.coords[n, 0].item()) + dx
            y = int(self.coords[n, 1].item()) + dy

            # como está padded, sumas half para pasar a coords en imagen padded
            x += half
            y += half
            # slicing (igual lógica que tu snippet, pero garantizando MxM)
            crops[:, n] = intensity_pad[:,0, y - half:y + half, x - half:x + half]
        return crops