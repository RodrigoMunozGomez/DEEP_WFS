import torch
import numpy as np

def crop_frame(cropType ,frame, crop_Noise,nnModel_input_type):
    if cropType == "pyr3_pupil":
        noise_px = 3
        if crop_Noise is True :   
            coord_noise_1Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_2Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_3Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()    
            coord_noise_1X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_2X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_3X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            sz_noise = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
        else:
            coord_noise_1Y = 0
            coord_noise_2Y = 0
            coord_noise_3Y = 0
            coord_noise_1X = 0
            coord_noise_2X = 0
            coord_noise_3X = 0
            sz_noise = 0
        
        sz = 135 + sz_noise
        coordY_P1 = 158
        coordX_P1 = 18
        coordY_P2 = 15
        coordX_P2 = 105
        coordY_P3 = 162
        coordX_P3 = 185

        coordY_P1 += coord_noise_1Y
        coordX_P1 += coord_noise_1X
        coordY_P2 += coord_noise_2Y
        coordX_P2 += coord_noise_2X
        coordY_P3 += coord_noise_3Y
        coordX_P3 += coord_noise_3X
        p1 = frame[...,coordY_P1:coordY_P1+sz,coordX_P1:coordX_P1+sz]
        p2 = frame[...,coordY_P2:coordY_P2+sz,coordX_P2:coordX_P2+sz]
        p3 = frame[...,coordY_P3:coordY_P3+sz,coordX_P3:coordX_P3+sz]
        
        if nnModel_input_type == "channels":
            out = torch.cat([p1, p2, p3], dim=1)

    if cropType == "pyr4_pupil":
        noise_px = 3
        if crop_Noise is True :   
            coord_noise_1Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_2Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_3Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_4Y = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_1X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_2X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_3X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            coord_noise_4X = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
            sz_noise = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
        else:
            coord_noise_1Y = 0
            coord_noise_2Y = 0
            coord_noise_3Y = 0
            coord_noise_4Y = 0
            coord_noise_1X = 0
            coord_noise_2X = 0
            coord_noise_3X = 0
            coord_noise_4X = 0
            sz_noise = 0

        sz = 128
        coordY_P1 = 15
        coordX_P1 = 14

        coordY_P2 = 12
        coordX_P2 = 146

        coordY_P3 = 149
        coordX_P3 = 17

        coordY_P4 = 146
        coordX_P4 = 149

        sz = sz + sz_noise
        coordY_P1 += coord_noise_1Y
        coordX_P1 += coord_noise_1X
        coordY_P2 += coord_noise_2Y
        coordX_P2 += coord_noise_2X
        coordY_P3 += coord_noise_3Y
        coordX_P3 += coord_noise_3X
        coordY_P4 += coord_noise_4Y
        coordX_P4 += coord_noise_4X

        frame = torch.flip(frame, dims=[-1]).clone()

        p1 = frame[...,coordY_P1:coordY_P1+sz,coordX_P1:coordX_P1+sz]
        p2 = frame[...,coordY_P2:coordY_P2+sz,coordX_P2:coordX_P2+sz]
        p3 = frame[...,coordY_P3:coordY_P3+sz,coordX_P3:coordX_P3+sz]
        p4 = frame[...,coordY_P4:coordY_P4+sz,coordX_P4:coordX_P4+sz]
        
        if nnModel_input_type == "channels":
            out = torch.cat([p1, p2, p3, p4], dim=1)
        else:
            h1 = torch.concat((p1,p2),dim=-1)
            h2 = torch.concat((p3,p4),dim=-1)
            out = torch.concat((h1,h2),dim=-2) 
        
    return out

    if cropType == "zoomOut50":
        noise_px = 3
        size_noise = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
        xCoord_noise = torch.randint(-noise_px,noise_px  + 1, (1,)).item()
        yCoord_noise = torch.randint(-noise_px,noise_px  + 1, (1,)).item()

        xCoord,yCoord = 37 + xCoord_noise , 24 + yCoord_noise
        sz = 256 + size_noise
        out = frame[...,yCoord:sz+yCoord,xCoord:sz+xCoord]
        return out
    
def addNoise(iwfs, vNoise):  
    if vNoise[1]:# camilo lo tiene [1,1,1e1,1] 
        iwfs = torch.poisson(iwfs*vNoise[2])/vNoise[2]
    iwfs = vNoise[3]*iwfs
    if isinstance(vNoise[0],list):
        rn = torch.tensor(np.random.uniform(vNoise[0][0],vNoise[0][1])).to(iwfs.dtype)
    else:
        rn = vNoise[0]
    owfs = iwfs + torch.normal(0,rn,size=iwfs.shape,device=iwfs.device)
    owfs.clamp_(min=0)
    return owfs 

def norm_I(I,norm=None):
        if norm==None:
            return I
        elif norm=='max':
            return I/255.0#/torch.amax(I,dim=(-2,-1),keepdim=True)
        elif norm=='zscore':
            return (I-torch.mean(I,dim=(-2,-1),keepdim=True))/torch.std(I,dim=(-2,-1),keepdim=True)
