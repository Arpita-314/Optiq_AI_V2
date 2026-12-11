"""Explicit allow-listed scientific model registry."""
from dataclasses import dataclass
from .models import reflectance, ring_response, blur
from .optics import propagate

@dataclass(frozen=True)
class ModelSpec:
    name: str
    version: str
    function: object
    description: str

class Registry:
    def __init__(self): self._models={}
    def register(self,spec):
        if not isinstance(spec,ModelSpec) or not callable(spec.function) or not spec.name or spec.name in self._models:
            raise ValueError("Invalid or duplicate model")
        self._models[spec.name]=spec
    def resolve(self,name):
        if name not in self._models: raise KeyError(name)
        return self._models[name].function
    def catalog(self):
        return [{"name":m.name,"version":m.version,"description":m.description} for m in self._models.values()]

def defaults():
    r=Registry()
    for name,fn,desc in [("reflectance",reflectance,"Lossless single film"),("ring",ring_response,"Lorentzian resonator"),("blur",blur,"Gaussian PSF"),("fresnel",propagate,"Paraxial periodic propagation")]:
        r.register(ModelSpec(name,"1",fn,desc))
    return r
