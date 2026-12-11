"""Adapters for external numerical software without requiring hardware."""
import numpy as np
from scipy import integrate
from .core import array

def scipy_ode(rhs,initial,times,rtol=1e-8,atol=1e-10):
    t=array(times); y=array(initial)
    if t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0) or y.ndim!=1: raise ValueError("Invalid ODE inputs")
    result=integrate.solve_ivp(rhs,(t[0],t[-1]),y,t_eval=t,rtol=rtol,atol=atol)
    if not result.success: raise RuntimeError(result.message)
    return {"times":result.t.tolist(),"states":result.y.T.tolist(),"solver":"scipy.solve_ivp"}

def numpy_model(function):
    """Wrap a trusted numerical callable as a JSON-compatible operation."""
    def run(parameters):
        result=np.asarray(function(**parameters))
        if np.iscomplexobj(result): return {"real":result.real.tolist(),"imag":result.imag.tolist()}
        if not np.isfinite(result).all(): raise ValueError("Nonfinite output")
        return result.tolist()
    return run
