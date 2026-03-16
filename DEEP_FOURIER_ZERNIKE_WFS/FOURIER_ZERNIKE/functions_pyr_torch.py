import math
import torch
import numpy as np
from torch import unsqueeze as UNZ

def predict_pupil_centers_m(alpha_deg, nhead, fovPx, ps_m, wvl_m, y_down=True, device="cpu"):
    """
    Predice centros (row, col) de las pupilas para nhead = 2..6 (y en general cualquier nhead>=2).
    - alpha_deg: grados
    - nhead: 2,3,4,5,6
    - fovPx: N (tamaño FFT), típicamente = pupil_nPx * samp
    - ps_m: pitch en metros (m)
    - wvl_m: longitud de onda en metros (m)
    - y_down: convención imagen. True => +row es hacia abajo.
              Si te queda invertido, pon y_down=False.
    """
    if nhead not in (2, 3, 4, 5, 6):
        raise ValueError("nhead debe ser 2, 3, 4, 5 o 6")

    alpha = torch.tensor(alpha_deg * math.pi/180, device=device, dtype=torch.float64)

    N = float(fovPx)
    ps_m = float(ps_m)
    wvl_m = float(wvl_m)

    # Magnitud del desplazamiento en píxeles (DFT shift theorem)
    s = (N * ps_m * torch.tan(alpha) / wvl_m).item()

    # Centro del frame (0-index)
    c = (N - 1.0) / 2.0

    step = 2.0 * math.pi / nhead
    thetas = [(i + 0.5) * step for i in range(nhead)]  # igual que tu phase en fourier_geometry

    centers = []
    for i, th in enumerate(thetas):
        dx = s * math.cos(th)                      # +col a la derecha
        dy = s * math.sin(th)                      # +row hacia abajo si y_down=True
        if not y_down:
            dy = -dy
        centers.append([int(np.round(c + dy))+2, int(np.round(c + dx))+2])   # (row, col)

    return np.flip(centers,axis=0)

def fourier_geometry(alpha,nhead,**kwargs):
    """
    Fourier geometry function generated a general geometry given nhead and alpha
    """
    def Heaviside(x):
        out = torch.zeros_like(x)
        out[x==0] = 0.5
        out[x>0] = 1 
        return out.to(torch.bool)
    def angle_wrap(X,Y):# consider that X is Y and Y is X
        O = torch.zeros_like(X)
        mask1 = Heaviside(X)*Heaviside(Y)#(X>=0) & (Y>=0)
        O[mask1] = torch.atan2(torch.abs(Y[mask1]),torch.abs(X[mask1]))
        mask2 = Heaviside(-X)*Heaviside(Y)#(X<0) & (Y>=0)
        O[mask2] = torch.atan2(Y[mask2],X[mask2])
        mask3 = Heaviside(-X)*Heaviside(-Y)#(X<0) & (Y<0)
        O[mask3] = torch.atan2(torch.abs(Y[mask3]),torch.abs(X[mask3])) + torch.pi
        mask4 = Heaviside(X)*Heaviside(-Y)#(X>=0) & (Y<0)
        O[mask4] = 2*torch.pi-torch.atan2(torch.abs(Y[mask4]),torch.abs(X[mask4]))
        return O
    precision = kwargs.get('precision',torch.float32)#get_precision(type='double'))
    device = kwargs.get('device', 'cpu')
    nPx = torch.tensor(kwargs.get('nPx',512), dtype=precision.int)
    wvl = torch.tensor(kwargs.get('wvl',635), dtype=precision.real)
    alpha = torch.tensor(alpha*torch.pi/180, dtype=precision.real,device=device)
    ps = torch.tensor(kwargs.get('ps',3.74e3), dtype=precision.real,device=device)   
    rooftop = (torch.tensor(kwargs.get('rooftop',0),dtype=precision.real,device=device)*ps)
    nhead = torch.tensor(nhead, dtype=precision.int)# con float funca mal
    # grid
    if nhead >= 2:
        # frequency grid
        x = torch.linspace( -(nPx-1)//2,(nPx-1)//2,nPx , dtype=precision.real,device=device)*ps
        X,Y = torch.meshgrid(x,x, indexing='ij')
        #
        step = torch.tensor(2*np.pi/nhead, dtype=precision.real)
        nTheta = torch.arange(0,2*np.pi+step,step, dtype=precision.real)
        k = 2*np.pi/wvl
        O_wrap = angle_wrap(X,Y)
        pyr = torch.zeros((nPx,nPx), dtype=precision.complex,device=device)
        beforeExp = torch.zeros_like(pyr, dtype=precision.real,device=device)
        for i in range( len(nTheta)-1 ):
            mask = (Heaviside( O_wrap-nTheta[i] )*Heaviside( nTheta[i+1]-O_wrap ))#< mask bool
            phase = (nTheta[i]+nTheta[i+1])/2
            cor = torch.cos(phase)*X + torch.sin(phase)*Y
            cor = ( (cor-rooftop)*(Heaviside(cor-rooftop).to(precision.real)) )# heaviside is made real}
            beforeExp += (mask.to(precision.real))*(k*torch.tan(alpha)*cor)
    elif nhead==0:
        beforeExp = torch.zeros((nPx,nPx),dtype=precision.complex,device=device)
    else:
        raise KeyError('Incorrect number of heads')
    afterExp = torch.exp( 1j*( beforeExp ) )
    fourierMask = UNZ( UNZ( torch.fft.fftshift( afterExp/torch.sum( torch.abs( afterExp.flatten() ) ) ) ,0) ,0)
    return torch.fft.fftshift(fourierMask)




