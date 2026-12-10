"""Small deterministic DAG executor. Trusted local Python callables only."""
from dataclasses import dataclass
from time import perf_counter
from .core import trace

@dataclass(frozen=True)
class Node:
    name: str
    run: object
    dependencies: tuple=()

def execute(nodes):
    nodes=list(nodes)
    table={n.name:n for n in nodes}
    if len(table)!=len(nodes): raise ValueError("Duplicate node")
    if any(d not in table for n in nodes for d in n.dependencies): raise ValueError("Missing dependency")
    # Validate entire graph before executing any node.
    pending=dict(table); order=[]
    while pending:
        ready=[n for n in pending.values() if all(d in order for d in n.dependencies)]
        if not ready: raise ValueError("Cycle detected")
        for n in ready: order.append(n.name); del pending[n.name]
    outputs={}; records=[]
    for name in order:
        node=table[name]; start=perf_counter()
        inputs={d:outputs[d] for d in node.dependencies}
        value=node.run(inputs)
        digest=trace(value)["sha256"]  # require finite JSON-serializable outputs
        outputs[name]=value
        records.append({"node":name,"dependencies":list(node.dependencies),"output_sha256":digest,"elapsed_s":perf_counter()-start})
    return {"outputs":outputs,"steps":records,"output_sha256":trace(outputs)["sha256"]}
