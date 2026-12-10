"""Reference forward models; no hardware control."""
import numpy as np
from scipy.ndimage import gaussian_filter

def reflectance(wavelength_nm, thickness_nm, n_film=1.46, n_substrate=3.5):
    """Normal-incidence single lossless film, air ambient, constant indices."""
    w=np.asarray(wavelength_nm,dtype=float)
    if not np.all(np.isfinite(w)) or np.any(w<=0) or not np.isfinite(thickness_nm) or thickness_nm<0 or min(n_film,n_substrate)<=0:
        raise ValueError("Invalid optical parameters")
    a=(1-n_film)/(1+n_film)
    b=(n_film-n_substrate)/(n_film+n_substrate)
    phase=np.exp(4j*np.pi*n_film*thickness_nm/w)
    return np.abs((a+b*phase)/(1+a*b*phase))**2

def blur(image, sigma_pixels):
    """Gaussian PSF surrogate, reflecting boundary."""
    if not np.isfinite(sigma_pixels) or sigma_pixels<0:
        raise ValueError("Invalid PSF")
    return gaussian_filter(np.asarray(image,dtype=float),sigma_pixels,mode="reflect")

def ring_response(wavelength_nm, resonance_nm, linewidth_nm, depth):
    """Phenomenological Lorentzian notch, not a Maxwell solver."""
    if linewidth_nm<=0 or not 0<=depth<=1:
        raise ValueError("Invalid resonance parameters")
    return 1-depth/(1+(2*(np.asarray(wavelength_nm)-resonance_nm)/linewidth_nm)**2)
