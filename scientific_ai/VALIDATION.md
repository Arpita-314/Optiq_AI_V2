# Validation protocol

The initial release is local and research-stage. Synthetic benchmarks are not evidence of real instrument performance.

1. Acquire independently measured film thickness and reflectance, with calibration and instrument metadata.
2. Hold out entire samples and instruments; never split adjacent wavelengths from one sample between training and test.
3. Compare classical fitting, learned surrogate, and naive baseline by MAE, failure rate and runtime.
4. Report uncertainty coverage on independent repeated measurements and investigate multi-modal likelihoods.
5. For microscopy compare against paired reference data, test structural hallucinations and inspect residuals.
6. For photonics compare measured spectra against physically appropriate electromagnetic models.
7. For adaptive planning compare measurement count against fixed and random policies at matched error.
8. No automatic hardware control without instrument-specific limits and supervised safety review.

The registry is local and trusted, not a remote marketplace. The container runs a CLI demo by default; the workbench remains loopback-only.

## Reproduce the numerical and synthetic benchmarks

Run `optiqai scientific-benchmark --seed 42 --trials 128` after installing the wheel. The command writes JSON, reports the NumPy and SciPy versions, and exits nonzero when an analytic reference exceeds its tolerance. CI retains the report for each Python version.

The analytical checks cover zero-thickness Fresnel reflectance, Lorentzian half-depth, phase of a single Fourier mode under periodic Fresnel propagation, and an ODE with a closed-form exponential solution. The thin-film study generates independent in-model observations with additive Gaussian noise. It reports fit MAE and empirical coverage for interior solutions with estimable local covariance. The independent holdout benchmark compares the learned ridge surrogate, classical fitting, and a constant baseline. Those empirical metrics are observations for the given seed and settings.

The examples use a simplified optical model and synthetic data. Validation on physical instruments requires independently measured references, calibration metadata, and repeat acquisitions.
