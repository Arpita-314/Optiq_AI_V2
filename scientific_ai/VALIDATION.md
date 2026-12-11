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
