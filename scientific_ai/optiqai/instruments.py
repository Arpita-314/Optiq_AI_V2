"""Explicit simulated instrument and measured CSV adapters."""
from dataclasses import dataclass
import csv
import numpy as np
from .core import Measurement
from .models import reflectance

@dataclass
class SimulatedSpectrometer:
    thickness_nm: float
    sigma: float=.002
    seed: int=42
    def acquire(self,wavelength_nm):
        w=np.asarray(wavelength_nm,dtype=float)
        if w.ndim!=1: raise ValueError("Expected vector")
        y=reflectance(w,self.thickness_nm)+np.random.default_rng(self.seed).normal(0,self.sigma,w.shape)
        return Measurement(y,self.sigma,"reflectance")

def read_spectrum(path,sigma):
    with open(path,newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    w=np.asarray([float(r["wavelength_nm"]) for r in rows])
    y=Measurement([float(r["reflectance"]) for r in rows],sigma,"reflectance")
    if w.size<8 or not np.isfinite(w).all() or np.any(w<=0) or np.any(y.values<0) or np.any(y.values>1): raise ValueError("Invalid spectrum")
    return w,y
