import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from optiqai.benchmarks import scientific_benchmark
from optiqai.jobs import JobStore, work_once
from optiqai.plugins import Operation, PluginRegistry, standard_registry
from optiqai.server import handler
from optiqai.specification import pin_spec, run_spec
from optiqai.store import RunStore


def workflow(operation="identity", parameters=None):
    return {"schema_version": 1, "steps": [
        {"id": "sample", "operation": operation, "parameters": parameters or {}}
    ]}


@contextmanager
def local_server(runs, jobs, registry):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(runs, jobs, registry)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.sqlite3"
        self.jobs = JobStore(self.path)
        self.registry = PluginRegistry()
        self.registry.register(Operation("identity", "1", lambda parameters: parameters))

    def test_pins_operation_and_preserves_original_spec(self):
        spec = workflow(parameters={"value": 21})
        pinned = pin_spec(spec, self.registry)
        self.registry.register(Operation("identity", "2", lambda parameters: 42), default=True)
        self.assertNotIn("operation_version", spec["steps"][0])
        self.assertEqual(run_spec(pinned, self.registry)["outputs"]["sample"], {"value": 21})
        self.assertEqual(run_spec(spec, self.registry)["outputs"]["sample"], 42)

    def test_idempotent_submission_retains_original_default(self):
        spec = workflow(parameters={"value": 21})
        first = self.jobs.submit(spec, self.registry, request_key="stable")
        self.registry.register(Operation("identity", "2", lambda parameters: 42), default=True)
        repeated = self.jobs.submit(spec, self.registry, request_key="stable")
        self.assertEqual(first["id"], repeated["id"])
        result = work_once(self.jobs, self.registry)
        self.assertEqual(result["result"]["outputs"]["sample"], {"value": 21})

    def test_upgrades_existing_queue_and_preserves_pending_job(self):
        spec = workflow(parameters={"value": 21})
        first = self.jobs.submit(spec, self.registry, request_key="upgrade")
        with sqlite3.connect(self.path) as db:
            db.execute("ALTER TABLE workflow_jobs RENAME TO new_queue")
            db.execute("""
                CREATE TABLE workflow_jobs (
                    id TEXT PRIMARY KEY, request_key TEXT UNIQUE, spec TEXT NOT NULL,
                    spec_sha256 TEXT NOT NULL, state TEXT NOT NULL, created TEXT NOT NULL,
                    updated TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
                    claim TEXT, result TEXT, result_sha256 TEXT, error TEXT
                )
            """)
            db.execute("""
                INSERT INTO workflow_jobs SELECT id, request_key, spec, spec_sha256, state,
                    created, updated, attempt, claim, result, result_sha256, error FROM new_queue
            """)
            db.execute("DROP TABLE new_queue")
        upgraded = JobStore(self.path)
        self.assertEqual(upgraded.submit(spec, self.registry, request_key="upgrade")["id"], first["id"])
        self.assertEqual(work_once(upgraded, self.registry)["result"]["outputs"]["sample"], {"value": 21})

    def test_reference_mutation_does_not_change_previous_output(self):
        self.registry.register(Operation("pop", "1", lambda p: p["value"].pop()))
        spec = workflow(parameters={"items": [1, 2]})
        spec["steps"].append({
            "id": "pop", "operation": "pop", "parameters": {"value": {"$ref": "sample.items"}},
        })
        result = run_spec(spec, self.registry)
        self.assertEqual(result["outputs"], {"sample": {"items": [1, 2]}, "pop": 2})

    def test_shared_queue_claims_once_and_preserves_runs(self):
        legacy = RunStore(self.path)
        record = legacy.save({"anything": "retained"})
        spec = workflow(parameters={"value": 1})
        with ThreadPoolExecutor(max_workers=8) as pool:
            submissions = list(pool.map(
                lambda _: self.jobs.submit(spec, self.registry, request_key="one"), range(12)
            ))
        job_id = submissions[0]["id"]
        self.assertEqual({job["id"] for job in submissions}, {job_id})
        with self.assertRaisesRegex(ValueError, "different workflow"):
            self.jobs.submit(workflow(parameters={"value": 2}), self.registry, request_key="one")
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: work_once(JobStore(self.path), self.registry), range(12)))
        self.assertEqual(sum(result is not None for result in results), 1)
        job = JobStore(self.path).get(job_id)
        self.assertEqual(job["state"], "succeeded")
        self.assertEqual(job["attempt"], 1)
        self.assertEqual(job["result"]["outputs"], {"sample": {"value": 1}})
        self.assertEqual(legacy.get(record["id"]), record)

    def test_abandoned_worker_cannot_write_after_retry(self):
        job = self.jobs.submit(workflow(), self.registry)
        _, token = self.jobs.claim()
        self.assertTrue(self.jobs.abandon(job["id"]))
        self.assertTrue(self.jobs.retry(job["id"]))
        self.assertFalse(self.jobs.finish(job["id"], token, result={"stale": True}))
        finished = work_once(self.jobs, self.registry)
        self.assertEqual(finished["state"], "succeeded")
        self.assertEqual(finished["attempt"], 2)

    def test_failed_execution_records_error(self):
        def fail(_):
            raise RuntimeError("intentional failure")

        self.registry.register(Operation("fail", "1", fail))
        job = self.jobs.submit(workflow("fail"), self.registry)
        finished = work_once(self.jobs, self.registry)
        self.assertEqual(finished["id"], job["id"])
        self.assertEqual(finished["state"], "failed")
        self.assertEqual(finished["error"], "RuntimeError: intentional failure")
        self.assertIsNone(finished["result"])

    def test_http_job_lifecycle(self):
        registry = standard_registry()
        spec = workflow("optics.ring", {
            "wavelength_nm": [1550], "resonance_nm": 1550, "linewidth_nm": 0.5, "depth": 0.75,
        })
        with local_server(RunStore(self.path), self.jobs, registry) as url:
            request = Request(
                f"{url}/api/jobs", data=json.dumps(spec).encode(),
                headers={"Content-Type": "application/json", "Idempotency-Key": "example"},
            )
            with urlopen(request, timeout=5) as response:
                self.assertEqual(response.status, 202)
                job = json.load(response)
            work_once(self.jobs, registry)
            with urlopen(f'{url}/api/jobs/{job["id"]}', timeout=5) as response:
                finished = json.load(response)
            self.assertEqual(finished["result"]["outputs"]["sample"], [0.25])
            with self.assertRaises(HTTPError) as error:
                urlopen(f"{url}/api/jobs/missing", timeout=5)
            self.assertEqual(error.exception.code, 404)
            error.exception.close()

    def test_analytical_benchmark(self):
        result = scientific_benchmark(seed=42, trials=8)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["reference_checks"]), 4)
        self.assertEqual(result["thin_film_intervals"]["interval_eligible"], 8)
        self.assertEqual(result["thin_film_intervals"]["failure_count"], 0)


if __name__ == "__main__":
    unittest.main()
