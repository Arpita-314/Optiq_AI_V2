"""Versioned JSON workflow specification with explicit input references."""
from .core import trace
from .workflow import Node, execute, execution_order


def _references(value):
    if isinstance(value, dict):
        if "$ref" in value:
            path = value["$ref"]
            if (set(value) != {"$ref"} or not isinstance(path, str)
                    or not path.split(".")[0].isidentifier()):
                raise ValueError("Invalid reference")
            yield path.split(".")[0]
        else:
            for child in value.values():
                yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


def _resolve(value, outputs):
    if isinstance(value, dict):
        if "$ref" in value:
            reference = value["$ref"]
            name, *keys = reference.split(".")
            result = outputs[name]
            try:
                for key in keys:
                    if isinstance(result, list):
                        result = result[int(key)]
                    elif isinstance(result, dict):
                        result = result[key]
                    else:
                        raise TypeError("Expected container")
            except (TypeError, KeyError, IndexError, ValueError) as error:
                raise ValueError(f"Cannot resolve reference {reference!r}") from error
            return trace(result)["payload"]
        return {key: _resolve(child, outputs) for key, child in value.items()}
    if isinstance(value, list):
        return [_resolve(child, outputs) for child in value]
    return value


def _compile(spec, registry):
    if not isinstance(spec, dict) or type(spec.get("schema_version")) is not int or spec["schema_version"] != 1:
        raise ValueError("Unsupported workflow schema")
    steps = spec.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 100:
        raise ValueError("Expected 1–100 steps")

    nodes = []
    versions = {}
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid step")
        name = step.get("id")
        if not isinstance(name, str) or not name.isidentifier() or name in versions:
            raise ValueError("Invalid or duplicate step ID")
        version = step.get("operation_version")
        if "operation_version" in step and (not isinstance(version, str) or not version):
            raise ValueError("Expected a nonempty operation version")
        operation_name = step.get("operation")
        operation = (registry.resolve(operation_name) if version is None
                     else registry.resolve(operation_name, version))
        parameters = step.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("Expected parameter object")
        dependencies = tuple(sorted(set(_references(parameters))))

        def run(inputs, operation=operation, parameters=parameters):
            return trace(operation.function(_resolve(parameters, inputs)))["payload"]

        nodes.append(Node(name, run, dependencies))
        versions[name] = {"operation": operation.name, "version": operation.version}
    return nodes, versions


def pin_spec(spec, registry):
    """Validate a workflow and snapshot the version of every operation."""
    snapshot = trace(spec)["payload"]
    nodes, versions = _compile(snapshot, registry)
    execution_order(nodes)
    for step in snapshot["steps"]:
        step["operation_version"] = versions[step["id"]]["version"]
    return snapshot


def run_spec(spec, registry):
    snapshot = trace(spec)
    nodes, versions = _compile(snapshot["payload"], registry)
    return {
        "schema_version": 1,
        "spec_sha256": snapshot["sha256"],
        "operations": versions,
        **execute(nodes),
    }
