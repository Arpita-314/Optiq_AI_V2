"""Paraxial scalar optics reference operators, SI units."""
import numpy as np
from .core import array

def propagate(field, wavelength_m, pitch_m, distance_m):
    """Fresnel transfer function on a periodic sampled grid."""
    u=np.asarray(field,dtype=complex)
    if u.ndim!=2 or not u.size or not np.isfinite(u).all() or not np.isfinite([wavelength_m,pitch_m,distance_m]).all() or min(wavelength_m,pitch_m)<=0:
        raise ValueError("Invalid sampled field or optical geometry")
    fy=np.fft.fftfreq(u.shape[0],pitch_m)
    fx=np.fft.fftfreq(u.shape[1],pitch_m)
    h=np.exp(2j*np.pi*distance_m/wavelength_m-1j*np.pi*wavelength_m*distance_m*(fy[:,None]**2+fx[None,:]**2))
    return np.fft.ifft2(np.fft.fft2(u)*h)

def free_space(distance_m):
    return np.array([[1.,distance_m],[0.,1.]])

def thin_lens(focal_m):
    if not np.isfinite(focal_m) or focal_m==0: raise ValueError("Invalid focal length")
    return np.array([[1.,0.],[-1./focal_m,1.]])

def cascade(*matrices):
    result=np.eye(2)
    for m in matrices:
        m=array(m)
        if m.shape!=(2,2): raise ValueError("Expected 2x2 matrix")
        result=m@result
    return result

def jones_retarder(phase_rad, angle_rad=0):
    c,s=np.cos(angle_rad),np.sin(angle_rad)
    r=np.array([[c,-s],[s,c]])
    return r@np.diag([1,np.exp(1j*phase_rad)])@r.T

def stokes(field):
    e=np.asarray(field,dtype=complex)
    if e.shape!=(2,) or not np.isfinite(e).all(): raise ValueError("Expected Jones vector")
    a,b=e
    return np.array([abs(a)**2+abs(b)**2,abs(a)**2-abs(b)**2,2*np.real(a*b.conjugate()),-2*np.imag(a*b.conjugate())])

def mueller(jones):
    """Mueller matrix for a deterministic Jones operator; S3=2 Im(Ex* Ey)."""
    j=np.asarray(jones,dtype=complex)
    if j.shape!=(2,2) or not np.isfinite(j).all(): raise ValueError("Expected Jones matrix")
    basis=[np.eye(2),np.diag([1,-1]),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]])]
    return np.array([[np.trace(a@j@b@j.conj().T).real/2 for b in basis] for a in basis])
