"""Trusted, explicit plugin registration; never import untrusted remote code."""
from dataclasses import dataclass
from typing import Callable
from importlib.metadata import entry_points

@dataclass(frozen=True)
class Operation:
    name: str
    version: str
    function: Callable
    description: str = ""

class PluginRegistry:
    def __init__(self):
        self._operations = {}
        self._defaults = {}

    def register(self, op, *, default=False):
        if (not isinstance(op, Operation) or not isinstance(op.name, str)
                or not op.name or not isinstance(op.version, str)
                or not op.version or not callable(op.function)):
            raise ValueError("Invalid operation")
        key = (op.name, op.version)
        if key in self._operations:
            raise ValueError("Duplicate operation version")
        self._operations[key] = op
        if default or op.name not in self._defaults:
            self._defaults[op.name] = op.version

    def resolve(self, name, version=None):
        if not isinstance(name, str) or (version is not None and not isinstance(version, str)):
            raise ValueError("Expected operation name and optional version")
        operation = self._operations.get((name, version or self._defaults.get(name)))
        if operation is None:
            raise ValueError(f"Unknown operation or version: {name} ({version})")
        return operation

    def catalog(self):
        return [
            {"name": op.name, "version": op.version, "description": op.description}
            for op in self._operations.values()
        ]

    def load_installed(self,allowlist):
        """Load only explicitly trusted installed entry points. Python code is not sandboxed."""
        for ep in entry_points(group="optiqai.operations"):
            if ep.name in allowlist: self.register(ep.load()())

def standard_registry():
    from .models import reflectance,ring_response
    from .core import Measurement,evaluate
    from .server import film_job
    from .learning import benchmark
    r=PluginRegistry()
    r.register(Operation("optics.reflectance","1",lambda p:reflectance(p["wavelength_nm"],p["thickness_nm"],p.get("n_film",1.46),p.get("n_substrate",3.5)).tolist(),"Single-film forward model"))
    r.register(Operation("optics.fit","1",lambda p:film_job(p["wavelength_nm"],p["reflectance"],p["sigma"],p.get("initial_nm",100))["outputs"],"Constrained spectral inference"))
    r.register(Operation("optics.ring","1",lambda p:ring_response(p["wavelength_nm"],p["resonance_nm"],p["linewidth_nm"],p["depth"]).tolist(),"Lorentzian resonator"))
    r.register(Operation("evaluate.residual","1",lambda p:evaluate(Measurement(p["observed"],p["sigma"]),p["predicted"],p.get("parameters",0)),"Noise-normalized residual"))
    r.register(Operation("benchmark.surrogate","1",lambda p:benchmark(p.get("seed",42),p.get("train_count",256),p.get("test_count",32)),"Synthetic supervised benchmark"))
    return r
