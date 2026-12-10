# OptiqAI

Research-stage scientific computing and experiment evaluation infrastructure.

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

No validated real-instrument integrations, calibrated cross-instrument transfer, trained AI, global uncertainty guarantees or enterprise observability yet. The optical examples are simplified research models. See [SDK documentation](scientific_ai/README.md).
