# OptiqAI

Scientific workflow execution, numerical inference, and experiment evaluation for a trusted local environment.

## Working application

The active implementation lives in [scientific_ai](scientific_ai). The original frontend is retained in [frontend](frontend) as a legacy prototype and includes simulated metrics; it is not the validated workbench.

```bash
cd scientific_ai
python -m pip install -e .
python -m unittest discover -s tests -v
python -m optiqai.server
```

Open http://127.0.0.1:8000 for real numerical execution, spectral fitting and local run history. The local server is not intended for public or multi-user deployment.

## Modules

- Physical forward models and constrained inference
- Fourier propagation, ABCD matrices, Jones and Mueller operators
- DAG execution with dependency validation
- Local SQLite experiment history and content hashes
- Local JSON HTTP endpoints and workbench
- Seeded synthetic optical demos and automated tests

## Limits

The optical models and learned surrogate are evaluated on analytical references and synthetic data. Physical instrument validation and shared multi-tenant deployment remain outside the verified scope. See [SDK documentation](scientific_ai/README.md).

## Developer tools (v0.3)

Run `python -m optiqai catalog`, `python -m optiqai benchmark`, or `python -m optiqai demo` from the installed package. The benchmark trains a ridge-regression inverse surrogate on synthetic spectra and compares against classical fitting and a constant baseline. A simulated spectrometer and CSV adapter are available. See [validation protocol](scientific_ai/VALIDATION.md).

Container: `cd scientific_ai && docker build -t optiqai . && docker run --rm optiqai` (CLI demo).

## Configurable workflows (v0.4)

`python -m optiqai workflow --spec examples/film_workflow.json` executes a versioned JSON graph from the scientific_ai directory. `python -m optiqai operations` lists built-in operations. See [plugin documentation](scientific_ai/PLUGINS.md). External plugins must be installed locally and explicitly trusted.

## Durable workflow execution (v1.0)

Install the package from `scientific_ai` to use the `optiqai` CLI. Versioned workflows can be submitted to a local SQLite queue and executed by cooperating worker processes. See the [SDK guide](scientific_ai/README.md) for submission, worker recovery, and the loopback API.

Run `optiqai scientific-benchmark` for the analytical checks and synthetic thin-film evaluation.
