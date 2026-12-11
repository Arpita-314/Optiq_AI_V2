"""Local, single-user HTTP application; do not expose to public networks."""
import argparse, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from pathlib import Path
import numpy as np
from .core import Measurement, fit, choose_measurement
from .models import reflectance
from .demo import run
from .store import RunStore
from .workflow import Node, execute

def film_job(wavelength, values, sigma, initial=100):
    w=np.asarray(wavelength,dtype=float)
    y=np.asarray(values,dtype=float)
    if w.ndim!=1 or y.shape!=w.shape or not 8<=w.size<=4096 or not np.isfinite(w).all() or np.any(w<200) or np.any(w>2500):
        raise ValueError("Require 8–4096 paired spectral samples, 200–2500 nm")
    if not np.isfinite(y).all() or np.any(y<0) or np.any(y>1): raise ValueError("Reflectance must be between zero and one")
    m=Measurement(y,sigma)
    model=lambda t:reflectance(w,t[0])
    def infer(_):
        return fit(model,m,[float(initial)],([1],[2000]))
    def report(inputs):
        f=inputs["fit"]; d=f["theta"][0]
        ranked=[]
        if f["covariance_local"] is not None and f["success"]:
            for wl in (450,550,650,750,850):
                g=(reflectance([wl],d+.01)-reflectance([wl],d-.01))/.02
                ranked.append((str(wl)+" nm",g,float(np.median(m.sigma)),1))
            ranked=choose_measurement(f["covariance_local"],ranked)
        return {"wavelength_nm":w.tolist(),"observed":y.tolist(),"predicted":model([d]).tolist(),"next_measurement":ranked}
    return execute([Node("fit",infer),Node("report",report,("fit",))])

def handler(store, jobs=None, registry=None):
    if jobs is not None and registry is None:
        from .plugins import standard_registry
        registry = standard_registry()

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def send_json(self,obj,status=200):
            body=json.dumps(obj,allow_nan=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=="/":
                body=Path(__file__).with_name("dashboard.html").read_bytes()
                self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
            elif path=="/api/health": self.send_json({"status":"ok"})
            elif path=="/api/runs": self.send_json(store.list())
            elif jobs is not None and path == "/api/operations":
                self.send_json(registry.catalog())
            elif jobs is not None and path.startswith("/api/jobs/"):
                job = jobs.get(path[len("/api/jobs/"):])
                self.send_json(job if job else {"error": "not found"}, 200 if job else 404)
            elif path.startswith("/api/runs/"):
                record=store.get(path.rsplit("/",1)[1]); self.send_json(record if record else {"error":"not found"},200 if record else 404)
            else: self.send_json({"error":"not found"},404)
        def do_POST(self):
            if self.headers.get("Origin") not in (None,"http://"+self.headers.get("Host","")):
                return self.send_json({"error":"origin not allowed"},403)
            try:
                size=int(self.headers.get("Content-Length","0"))
                if not 0<size<=250000: raise ValueError("Invalid body length")
                if self.headers.get_content_type()!="application/json": raise ValueError("JSON required")
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict): raise ValueError("JSON object required")
                if self.path == "/api/jobs" and jobs is not None:
                    job = jobs.submit(data, registry, request_key=self.headers.get("Idempotency-Key"))
                    return self.send_json(job, 202)
                if self.path=="/api/demo": result={"kind":"synthetic_demo","result":run(int(data.get("seed",42)))}
                elif self.path=="/api/fit":
                    result={"kind":"thin_film","result":film_job(data["wavelength_nm"],data["reflectance"],data["sigma"],data.get("initial_nm",100))}
                else: return self.send_json({"error":"not found"},404)
                self.send_json(store.save(result),201)
            except (ValueError,TypeError,KeyError,OverflowError) as e:
                self.send_json({"error":str(e)},400)
    return Handler

def main():
    from .jobs import JobStore

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default="optiqai-runs.sqlite3")
    parser.add_argument("--enable-jobs", action="store_true")
    args = parser.parse_args()
    jobs = JobStore(args.db) if args.enable_jobs else None
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(RunStore(args.db), jobs)) as server:
        print(f"OptiqAI running at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
