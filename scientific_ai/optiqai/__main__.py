import argparse,json
from .demo import run
from .learning import benchmark
from .registry import defaults

def main():
    p=argparse.ArgumentParser(description="OptiqAI scientific SDK")
    p.add_argument("command",choices=["demo","benchmark","catalog"])
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    result=run(a.seed) if a.command=="demo" else benchmark(a.seed) if a.command=="benchmark" else defaults().catalog()
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":main()
