"""Versioned JSON workflow specification with explicit input references."""
import json
from .core import trace
from .workflow import Node,execute

def run_spec(spec,registry):
    if not isinstance(spec,dict) or spec.get("schema_version")!=1: raise ValueError("Unsupported workflow schema")
    steps=spec.get("steps")
    if not isinstance(steps,list) or not 1<=len(steps)<=100: raise ValueError("Expected 1–100 steps")
    names=set(); nodes=[]; versions={}
    def refs(x):
        if isinstance(x,dict):
            if "$ref" in x:
                if set(x)!={"$ref"} or not isinstance(x["$ref"],str): raise ValueError("Invalid reference")
                return {x["$ref"].split(".")[0]}
            return set().union(*(refs(v) for v in x.values()))
        if isinstance(x,list): return set().union(*(refs(v) for v in x))
        return set()
    def resolve(x,outputs):
        if isinstance(x,dict):
            if "$ref" in x:
                keys=x["$ref"].split("."); value=outputs[keys[0]]
                for key in keys[1:]: value=value[int(key)] if isinstance(value,list) else value[key]
                return value
            return {k:resolve(v,outputs) for k,v in x.items()}
        if isinstance(x,list): return [resolve(v,outputs) for v in x]
        return x
    for step in steps:
        if not isinstance(step,dict): raise ValueError("Invalid step")
        name=step.get("id")
        if not isinstance(name,str) or not name.isidentifier() or name in names: raise ValueError("Invalid or duplicate step ID")
        names.add(name); op=registry.resolve(step.get("operation")); params=step.get("parameters",{})
        if not isinstance(params,dict): raise ValueError("Expected parameter object")
        deps=tuple(sorted(refs(params))); versions[name]={"operation":op.name,"version":op.version}
        nodes.append(Node(name,lambda inputs,op=op,params=params:op.function(resolve(params,inputs)),deps))
    result=execute(nodes)
    return {"schema_version":1,"spec_sha256":trace(spec)["sha256"],"operations":versions,**result}
