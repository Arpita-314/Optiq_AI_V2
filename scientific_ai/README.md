# OptiqAI Scientific SDK

OptiqAI runs numerical models, inference and evaluation as versioned scientific workflows. It provides a Python SDK, an installed CLI, and a single-user workbench. The original frontend remains a separate prototype in the repository.

## Install and run

From this directory with Python 3.10 or later:

```bash
python -m pip install .
optiqai operations
optiqai validate --spec examples/film_workflow.json
optiqai workflow --spec examples/film_workflow.json
optiqai scientific-benchmark --seed 42 --trials 128
python -m optiqai.server
```

Open http://127.0.0.1:8000 for the workbench. The server binds to loopback and assumes a single trusted user.

## Durable workflows

Use the same database file for submitters and workers on one machine:

```bash
optiqai submit --spec examples/film_workflow.json --db runs.sqlite3 --request-key film-01
optiqai worker --once --db runs.sqlite3
optiqai job --job-id JOB_ID --db runs.sqlite3
```

The submit response contains the job ID. Leave off `--once` to run a polling worker. Multiple worker processes can claim from the same queue. Each claim and terminal state transition is atomic, and operation versions are pinned at submission. A repeated request key with the same input returns the original job. Retrying failed jobs keeps the same spec and increments the attempt number when a worker claims it.

If a worker exits during an operation, the job remains running. After confirming the original worker has stopped, use `optiqai abandon --job-id JOB_ID --db runs.sqlite3`, then `optiqai retry --job-id JOB_ID --db runs.sqlite3`. Use idempotent operations when they have external side effects. An operation can perform a side effect before the worker records its outcome.

For a loopback HTTP client, start `python -m optiqai.server --enable-jobs --db runs.sqlite3` and run a worker against that file. Submit a workflow object with `POST /api/jobs` and optionally send an `Idempotency-Key` header. The server returns HTTP 202 and the job record. Use `GET /api/jobs/{id}` for status and terminal output, and `GET /api/operations` for available operation versions. The existing demonstration and fitting routes continue to write their run history.

Use a local filesystem for SQLite. The queue is single-host. Remote or multi-tenant deployment requires a shared execution backend, authentication, and resource isolation. Load only trusted operations. Content hashes detect incidental changes to stored specs and results.

## Extend the SDK

Implement an operation that accepts a JSON parameter object and returns finite JSON data. Register it with an explicit name and version. The Python SDK can use a custom registry for direct workflows and durable workers. Keep registered versions available for queued jobs. See [Plugins](PLUGINS.md).

See [Validation](VALIDATION.md) for numerical tolerances, synthetic data assumptions, and the measurements required to validate performance on physical instruments.

See the [thin-film batch pilot](PILOT.md) for comparing reflectance CSVs to reference thicknesses.
