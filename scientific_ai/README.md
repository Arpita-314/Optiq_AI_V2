# OptiqAI Scientific AI Core (v0.1)

An offline, research-stage scientific inference and evaluation SDK in the existing OptiqAI repository. Existing frontend and deployment settings are preserved.

## Quickstart
```bash
cd scientific_ai
python -m pip install -e .
python -m unittest discover -s tests -v
python -m optiqai.demo
```

## Architecture

Measurement (values, noise, units) -> physical forward model -> constrained least-squares inference -> residual evaluation -> local uncertainty / measurement ranking -> content hash.

Three seeded reference workflows: single-film reflectance, Gaussian PSF imaging, Lorentzian resonator fitting. The imaging example is a sharpening baseline, not a trained AI model. The ring model is phenomenological, not electromagnetic inverse design.

## Scientific boundaries

Independent Gaussian noise is assumed. Local covariance is a linear approximation, not a global uncertainty guarantee; active bounds and multimodality can invalidate it. The planner uses local scalar information gain per cost, not full Bayesian experimental design. Residual agreement alone does not establish structural fidelity. Content hashes detect changes to a payload but do not authenticate its origin. All demos are synthetic. No real instrument control, commercial service, trained neural network, or experimental validation is included.

## Next validation gates

Measured spectra with reference thickness; multiple instruments and calibration transfer; empirical interval coverage; paired microscopy data and structural fidelity; real photonic measurements; instrument adapters and safe execution policies; persistent experiment tracing and enterprise observability. Compare against established baselines before making performance claims.
