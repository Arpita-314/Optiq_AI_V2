import argparse,json
from .demo import run
from .learning import benchmark
from .registry import defaults
from .plugins import standard_registry
from .specification import run_spec
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description="OptiqAI scientific SDK")
    p.add_argument("command",choices=["demo","benchmark","catalog","operations","workflow"])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--spec",type=Path)
    a=p.parse_args()
    if a.command=="workflow" and not a.spec: p.error("--spec required")
    result=run(a.seed) if a.command=="demo" else benchmark(a.seed) if a.command=="benchmark" else defaults().catalog() if a.command=="catalog" else standard_registry().catalog() if a.command=="operations" else run_spec(json.loads(a.spec.read_text()),standard_registry())
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
