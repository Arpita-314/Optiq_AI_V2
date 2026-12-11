"""Deterministic DAG execution for trusted local Python callables."""
from dataclasses import dataclass
from time import perf_counter

from .core import trace


@dataclass(frozen=True)
class Node:
    name: str
    run: object
    dependencies: tuple = ()


def execution_order(nodes):
    """Validate the entire graph and preserve declaration order within each level."""
    nodes = list(nodes)
    table = {node.name: node for node in nodes}
    if len(table) != len(nodes):
        raise ValueError("Duplicate node")
    position = {name: index for index, name in enumerate(table)}
    dependents = {name: [] for name in table}
    incoming = {}
    ready = []
    for node in nodes:
        dependencies = set(node.dependencies)
        incoming[node.name] = len(dependencies)
        if not dependencies:
            ready.append(node.name)
        for dependency in dependencies:
            if dependency not in table:
                raise ValueError("Missing dependency")
            dependents[dependency].append(node.name)

    order = []
    while ready:
        next_level = []
        for name in ready:
            order.append(table[name])
            for dependent in dependents[name]:
                incoming[dependent] -= 1
                if incoming[dependent] == 0:
                    next_level.append(dependent)
        ready = sorted(next_level, key=position.__getitem__)
    if len(order) != len(nodes):
        raise ValueError("Cycle detected")
    return order


def execute(nodes):
    outputs = {}
    records = []
    for node in execution_order(nodes):
        start = perf_counter()
        inputs = {name: outputs[name] for name in node.dependencies}
        value = node.run(inputs)
        digest = trace(value)["sha256"]
        outputs[node.name] = value
        records.append({
            "node": node.name,
            "dependencies": list(node.dependencies),
            "output_sha256": digest,
            "elapsed_s": perf_counter() - start,
        })
    return {"outputs": outputs, "steps": records, "output_sha256": trace(outputs)["sha256"]}
