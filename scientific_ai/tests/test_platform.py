import unittest,tempfile
from pathlib import Path
import numpy as np
from optiqai.optics import propagate,free_space,thin_lens,cascade,jones_retarder,stokes,mueller
from optiqai.workflow import Node,execute
from optiqai.store import RunStore
from optiqai.server import film_job,handler
from optiqai.models import reflectance
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen,Request
import json

class PlatformTests(unittest.TestCase):
    def test_propagation(self):
        u=np.random.default_rng(42).normal(size=(16,16))
        np.testing.assert_allclose(propagate(u,500e-9,1e-6,0),u,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(propagate(u,500e-9,1e-6,.01)),np.linalg.norm(u))
    def test_abcd(self):
        np.testing.assert_allclose(cascade(free_space(.1),thin_lens(.1)),[[1,.1],[-10,0]],atol=1e-12)
    def test_polarization(self):
        j=jones_retarder(np.pi/2,.3);e=np.array([1,.2j])
        np.testing.assert_allclose(mueller(j)@stokes(e),stokes(j@e),atol=1e-12)
    def test_dag(self):
        r=execute([Node("b",lambda x:x["a"]+1,("a",)),Node("a",lambda _:2)])
        self.assertEqual(r["outputs"]["b"],3)
    def test_cycle(self):
        with self.assertRaises(ValueError): execute([Node("a",lambda _:0,("a",))])
    def test_store(self):
        with tempfile.TemporaryDirectory() as d:
            s=RunStore(Path(d)/"runs.db");r=s.save({"x":2})
            self.assertEqual(s.get(r["id"]),r);self.assertEqual(len(s.list()),1)
    def test_film(self):
        w=np.linspace(450,850,100)
        r=film_job(w,reflectance(w,120),.002)
        self.assertAlmostEqual(r["outputs"]["fit"]["theta"][0],120,places=5)
    def test_http(self):
        with tempfile.TemporaryDirectory() as d:
            s=RunStore(Path(d)/"runs.db")
            with ThreadingHTTPServer(("127.0.0.1",0),handler(s)) as server:
                thread=Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    base="http://127.0.0.1:"+str(server.server_port)
                    with urlopen(base+"/") as r:self.assertIn(b"Experiment Workbench",r.read())
                    req=Request(base+"/api/demo",data=b'{"seed":42}',headers={"Content-Type":"application/json"})
                    with urlopen(req) as r:self.assertEqual(r.status,201)
                    with urlopen(base+"/api/runs") as r:self.assertEqual(len(json.load(r)),1)
                finally:server.shutdown();thread.join()

if __name__=="__main__": unittest.main()
