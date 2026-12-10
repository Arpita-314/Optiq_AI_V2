"""Numerical primitives for reproducible, offline scientific inference."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from scipy.optimize import least_squares

def array(x):
    a = np.asarray(x, dtype=float)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("Expected finite nonempty data")
    return a

@dataclass(frozen=True)
class Measurement:
    values: object
    sigma: object
    units: str = "dimensionless"
    def __post_init__(self):
        y = array(self.values).copy()
        s = np.broadcast_to(array(self.sigma), y.shape).copy()
        if np.any(s <= 0):
            raise ValueError("Noise scale must be positive")
        y.setflags(write=False)
        s.setflags(write=False)
        object.__setattr__(self, "values", y)
        object.__setattr__(self, "sigma", s)

def evaluate(measurement, prediction, parameters=0):
    p = array(prediction)
    if p.shape != measurement.values.shape:
        raise ValueError("Prediction shape mismatch")
    residual = p - measurement.values
    chi2 = float(np.sum((residual / measurement.sigma)**2))
    dof = residual.size - parameters
    return {"rmse": float(np.sqrt(np.mean(residual**2))), "chi2": chi2,
            "reduced_chi2": chi2/dof if dof > 0 else None, "dof": dof}

def fit(model, measurement, initial, bounds):
    def residual(theta):
        p = array(model(theta))
        if p.shape != measurement.values.shape:
            raise ValueError("Model shape mismatch")
        return ((p-measurement.values)/measurement.sigma).ravel()
    result = least_squares(residual, array(initial), bounds=bounds)
    j = result.jac
    singular = np.linalg.svd(j, compute_uv=False)
    rank = np.linalg.matrix_rank(j)
    identifiable = bool(rank == j.shape[1] and singular[-1] > singular[0]*1e-8)
    covariance = np.linalg.pinv(j.T @ j) if identifiable else None
    return {"theta": result.x.tolist(), "success": bool(result.success),
            "identifiable_local": identifiable,
            "covariance_local": covariance.tolist() if covariance is not None else None,
            "active_bounds": result.active_mask.tolist(),
            "evaluation": evaluate(measurement, model(result.x), len(result.x))}

def choose_measurement(covariance, candidates):
    """Rank scalar observations by local Gaussian information gain per cost."""
    c = array(covariance)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.allclose(c,c.T) or np.min(np.linalg.eigvalsh(c)) < -1e-10:
        raise ValueError("Expected positive semidefinite covariance")
    scores = []
    for name, sensitivity, sigma, cost in candidates:
        g = array(sensitivity)
        if g.shape != (c.shape[0],) or not np.isfinite(sigma) or not np.isfinite(cost) or sigma <= 0 or cost <= 0:
            raise ValueError("Invalid candidate")
        score = 0.5*np.log1p(max(0,float(g@c@g))/sigma**2)/cost
        scores.append((name,float(score)))
    return sorted(scores,key=lambda x:x[1],reverse=True)

def trace(payload):
    canonical = json.dumps(payload, sort_keys=True, separators=(",",":"), allow_nan=False)
    return {"sha256": hashlib.sha256(canonical.encode()).hexdigest(), "payload": json.loads(canonical)}
