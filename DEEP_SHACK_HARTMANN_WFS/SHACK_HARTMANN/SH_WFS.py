import torch
import numpy as np
from GENERAL_FUNCTIONS.functions_torch import *
from SHACK_HARTMANN.functions_sh_torch import *

class SH:
    # Simulation Shack-hartmann (torch).
    def __init__(
            self,
            wavelength = 635e-9,
            pixel_pitch = 3.74e-6,
            pupil_px = 256,
            nLenses = 4, # multiplos de 2
            microLens_focal_length = 25e-3,
            microlens_pupil_type = "circle", # square
            samp = 2,
            device = "cpu",
            precision = None,
            return_type = "full_frame" # pupils
            ):
        self.pupil_px = int(pupil_px)
        self.microlens_pupil_type = microlens_pupil_type
        self.nLenses = int(nLenses)
        self.pixel_pitch = float(pixel_pitch)
        self.wavelength = float(wavelength)
        self.microLens_focal_length = float(microLens_focal_length)
        self.samp = samp
        self.device = device
        self.precision = precision
        self.return_type = return_type
        if (self.pupil_px % self.nLenses != 0):
            raise ValueError("pupil_px debe ser divisible por nLenses.")
        self.microLens_px = self.pupil_px//self.nLenses
        if self.microlens_pupil_type == "circle":
            self.microLens_pupil = circular_pupil(n = self.microLens_px,
                                        device=self.device,
                                        dtype=self.precision.real).unsqueeze(0).unsqueeze(0)
        else:
            self.microLens_pupil = torch.ones((1,1,self.microLens_px,self.microLens_px),device=device,dtype=self.precision.real)
        self.microLens_phase = lens2phase(n = self.microLens_px,
                                    f = self.microLens_focal_length,
                                    pixel_pitch=self.pixel_pitch,
                                    wavelength=self.wavelength,
                                    device=self.device,
                                    dtype=self.precision.real).unsqueeze(0).unsqueeze(0)
        self.microlens_array = (self.microLens_pupil*torch.exp(1j * self.microLens_phase * self.microLens_pupil)).repeat(1,self.nLenses*self.nLenses,1,1)
        self.piston_square = torch.ones((1,1,self.pupil_px,self.pupil_px),device=self.device).to(self.precision.real)
        self.piston_circle = circular_pupil(self.pupil_px,device=self.device).to(self.precision.real).unsqueeze(0).unsqueeze(0)
        self.piston_square_prop = self.propagate(phi=self.piston_square,pupil=self.piston_square)
        self.piston_circle_prop = self.propagate(phi=self.piston_circle,pupil=self.piston_circle)
    def propagate(self,phi,pupil):
        wavefront = pupil * torch.exp(1j * phi * pupil)
        wavefront_split = split_rowmajor(wavefront, M=self.nLenses)          
        wavefrontXlens = wavefront_split * self.microlens_array              
        Npad = self.microLens_px * self.samp
        wavefront_pad = pad2size(wavefrontXlens, (Npad, Npad))  
        E = torch.fft.fft2(wavefront_pad, dim=(-2, -1))
        E = torch.fft.fftshift(E, dim=(-2, -1))
        propagation = (E.abs() ** 2)                                    
        sensor = overlap_from_psf(propagation, samp=self.samp, pupil_px=self.pupil_px)  
            # --- FIX: recorte centrado, válido para cualquier samp ---
        H, W = sensor.shape[-2], sensor.shape[-1]
        if (H, W) != (self.pupil_px, self.pupil_px):
            if H < self.pupil_px or W < self.pupil_px:
                raise ValueError(
                    f"overlap_from_psf devolvió {H}x{W}, menor que pupil_px={self.pupil_px}."
                )
            top  = (H - self.pupil_px) // 2
            left = (W - self.pupil_px) // 2
            sensor = sensor[:, top:top + self.pupil_px, left:left + self.pupil_px].unsqueeze(1)
        if self.return_type == "full_frame":
            return sensor
        elif self.return_type == "pupils":
            return split_rowmajor(sensor,self.nLenses)