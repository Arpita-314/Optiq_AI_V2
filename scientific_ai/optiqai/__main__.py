import argparse
import json
from pathlib import Path
from time import sleep

from .benchmarks import scientific_benchmark
from .demo import run
from .jobs import JobStore, work_once
from .learning import benchmark
from .plugins import standard_registry
from .registry import defaults
from .specification import pin_spec, run_spec


def _print(result):
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="OptiqAI scientific SDK")
    parser.add_argument("command", choices=[
        "demo", "benchmark", "catalog", "operations", "workflow", "validate",
        "scientific-benchmark", "submit", "job", "worker", "retry", "abandon",
    ])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--db", type=Path, default=Path("optiqai-runs.sqlite3"))
    parser.add_argument("--job-id")
    parser.add_argument("--request-key")
    parser.add_argument("--once", action="store_true", help="Claim at most one job")
    args = parser.parse_args(argv)
    command = args.command
    if command in {"workflow", "validate", "submit"} and args.spec is None:
        parser.error("--spec required")
    if command in {"job", "retry", "abandon"} and args.job_id is None:
        parser.error("--job-id required")

    try:
        if command == "demo":
            result = run(args.seed)
        elif command == "benchmark":
            result = benchmark(args.seed)
        elif command == "scientific-benchmark":
            result = scientific_benchmark(args.seed, args.trials)
            _print(result)
            return 0 if result["passed"] else 1
        elif command == "catalog":
            result = defaults().catalog()
        elif command == "operations":
            result = standard_registry().catalog()
        elif command in {"workflow", "validate", "submit"}:
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            registry = standard_registry()
            if command == "workflow":
                result = run_spec(spec, registry)
            elif command == "validate":
                result = pin_spec(spec, registry)
            else:
                result = JobStore(args.db).submit(spec, registry, request_key=args.request_key)
        else:
            store = JobStore(args.db)
            if command == "worker":
                registry = standard_registry()
                while True:
                    result = work_once(store, registry)
                    if args.once:
                        _print(result)
                        return int(result is not None and result["state"] == "failed")
                    if result is None:
                        sleep(0.5)
                    else:
                        _print(result)
            else:
                if command == "retry" and not store.retry(args.job_id):
                    parser.error("Expected a failed job")
                if command == "abandon" and not store.abandon(args.job_id):
                    parser.error("Expected a running job")
                result = store.get(args.job_id)
                if result is None:
                    parser.error("Job not found")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return 130

    _print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
