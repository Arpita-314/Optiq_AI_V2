"""Reproducible numerical checks and synthetic optical evaluation."""
from importlib.metadata import version
from time import perf_counter

import numpy as np

from .core import Measurement, fit
from .integrations import scipy_ode
from .learning import benchmark
from .models import reflectance, ring_response
from .optics import propagate


def _reference_checks():
    wavelength = 532e-9
    pitch = 8e-6
    distance = 0.02
    size = 32
    frequency = 3 / (size * pitch)
    field = np.tile(np.exp(2j * np.pi * 3 * np.arange(size) / size), (size, 1))
    expected_phase = np.exp(2j * np.pi * distance / wavelength
                            - 1j * np.pi * wavelength * distance * frequency**2)
    propagated = propagate(field, wavelength, pitch, distance)

    times = np.linspace(0, 3, 25)
    ode = scipy_ode(lambda time, state: -state, [1], times)
    checks = [
        ("air_substrate_fresnel", np.max(np.abs(
            reflectance([450, 650, 850], 0) - ((1 - 3.5) / (1 + 3.5))**2
        )), 1e-12),
        ("ring_half_depth", np.max(np.abs(
            ring_response([1549.75, 1550, 1550.25], 1550, 0.5, 0.8) - [0.6, 0.2, 0.6]
        )), 1e-12),
        ("fresnel_fourier_mode", np.max(np.abs(propagated - expected_phase * field)), 1e-10),
        ("ode_exponential_decay", np.max(np.abs(
            np.asarray(ode["states"])[:, 0] - np.exp(-times)
        )), 1e-7),
    ]
    return [
        {"name": name, "max_abs_error": float(error), "tolerance": tolerance,
         "passed": bool(error <= tolerance)}
        for name, error, tolerance in checks
    ]


def _film_coverage(seed, trials):
    rng = np.random.default_rng(seed)
    wavelengths = np.linspace(450, 850, 80)
    sigma = 0.002
    absolute_errors = []
    eligible = 0
    covered = 0
    failures = 0
    for _ in range(trials):
        thickness = rng.uniform(85, 155)

        def model(theta):
            return reflectance(wavelengths, theta[0])

        observed = model([thickness]) + rng.normal(0, sigma, wavelengths.size)
        fit_result = fit(model, Measurement(observed, sigma), [120], ([80], [160]))
        if not fit_result["success"]:
            failures += 1
            continue
        error = abs(fit_result["theta"][0] - thickness)
        absolute_errors.append(error)
        covariance = fit_result["covariance_local"]
        if covariance is not None and not any(fit_result["active_bounds"]):
            eligible += 1
            covered += error <= 1.959963984540054 * float(np.sqrt(covariance[0][0]))
    return {
        "trials": trials,
        "failure_count": failures,
        "mae_nm": float(np.mean(absolute_errors)) if absolute_errors else None,
        "interval_eligible": eligible,
        "interval_covered": int(covered),
        "nominal_coverage": 0.95,
        "empirical_coverage": covered / eligible if eligible else None,
    }


def scientific_benchmark(seed=42, trials=128):
    """Report analytic tolerances and held-out synthetic measurements."""
    if type(trials) is not int or not 1 <= trials <= 4096:
        raise ValueError("Expected 1–4096 trials")
    start = perf_counter()
    checks = _reference_checks()
    coverage_seed, surrogate_seed = np.random.SeedSequence(seed).generate_state(2)
    coverage = _film_coverage(int(coverage_seed), trials)
    surrogate = benchmark(int(surrogate_seed))
    return {
        "protocol_version": 1,
        "seed": seed,
        "synthetic": True,
        "dependencies": {"numpy": version("numpy"), "scipy": version("scipy")},
        "reference_checks": checks,
        "passed": all(check["passed"] for check in checks),
        "thin_film_intervals": coverage,
        "thin_film_surrogate": surrogate,
        "elapsed_s": perf_counter() - start,
    }
