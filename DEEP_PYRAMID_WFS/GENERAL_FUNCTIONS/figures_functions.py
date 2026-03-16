import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from PIL import Image, ImageDraw, ImageFont

def image_with_squares(img, centers, side,
                       cmap="hot", color="lime", lw=2,
                       text_color=None, text_size=14, text_offset=2,
                       text_bg_alpha=120):
    """
    Retorna una imagen RGB (uint8) con cuadrados y números, lista para ax.imshow().

    - img: (H,W) o (H,W,3) como numpy o torch
    - centers: (K,2) (row, col) en TU convención (la misma que te funciona)
    - side: lado del cuadrado (pixeles)
    """
    # torch -> numpy
    if hasattr(img, "detach"):
        img = img.detach().cpu().numpy()
    if hasattr(centers, "detach"):
        centers = centers.detach().cpu().numpy()

    img = np.asarray(img)
    centers = np.asarray(centers)

    # 1) Convertir img a RGB uint8
    if img.ndim == 2:  # grayscale -> aplicar cmap
        vmin, vmax = float(np.min(img)), float(np.max(img))
        if vmax == vmin:
            vmax = vmin + 1e-6
        norm = (img - vmin) / (vmax - vmin)
        rgba = plt.get_cmap(cmap)(np.clip(norm, 0, 1))  # float RGBA 0..1
        rgb_u8 = (rgba[..., :3] * 255).astype(np.uint8)
    elif img.ndim == 3 and img.shape[2] >= 3:
        rgb = img[..., :3]
        if rgb.dtype != np.uint8:
            # si viene float [0,1] o similar
            rgb = np.clip(rgb, 0, 1) if rgb.max() <= 1.5 else np.clip(rgb, 0, 255)
            rgb_u8 = (rgb * 255).astype(np.uint8) if rgb.max() <= 1.5 else rgb.astype(np.uint8)
        else:
            rgb_u8 = rgb.copy()
    else:
        raise ValueError(f"Formato de imagen no soportado: shape={img.shape}")

    # 2) Preparar dibujo PIL
    H, W = rgb_u8.shape[:2]
    pil = Image.fromarray(rgb_u8, mode="RGB")
    draw = ImageDraw.Draw(pil, mode="RGBA")

    # Colores
    r, g, b = [int(255*x) for x in mcolors.to_rgb(color)]
    if text_color is None:
        tr, tg, tb = r, g, b
    else:
        tr, tg, tb = [int(255*x) for x in mcolors.to_rgb(text_color)]

    # Fuente (default)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", text_size)
    except:
        font = ImageFont.load_default()

    half = side / 2.0

    # 3) Dibujar cuadrados + numeración
    for i, (row, col) in enumerate(centers, start=1):
        # Mantengo TU convención (la que te funcionó):
        x0 = float(row - half)
        y0 = float(col - half)
        x1 = x0 + side
        y1 = y0 + side

        # Clip opcional a bordes (para no salirte)
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(W-1, x1), min(H-1, y1)

        # Rectángulo (contorno con "lw")
        for t in range(lw):
            draw.rectangle([x0c - t, y0c - t, x1c + t, y1c + t], outline=(r, g, b, 255))

        # Texto (esquina sup-izq del cuadrado)
        label = str(i)
        tx = int(x0c + text_offset)
        ty = int(y0c + text_offset)

        # fondo semitransparente del texto
        bbox = draw.textbbox((tx, ty), label, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0, text_bg_alpha))
        draw.text((tx, ty), label, font=font, fill=(tr, tg, tb, 255))

    return np.array(pil)  # (H,W,3) uint8

