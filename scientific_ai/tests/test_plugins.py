import unittest
import numpy as np
from optiqai.plugins import standard_registry,Operation
from optiqai.specification import run_spec
from optiqai.integrations import scipy_ode,numpy_model

class PluginTests(unittest.TestCase):
    def test_catalog(self):
        r=standard_registry(); self.assertEqual(len(r.catalog()),5)
        with self.assertRaises(ValueError):r.resolve("unknown")
    def test_workflow(self):
        r=standard_registry()
        w=[450,500,550,600,650,700,750,800]
        s={"schema_version":1,"steps":[{"id":"fit","operation":"optics.fit","parameters":{"wavelength_nm":w,"reflectance":{"$ref":"model"},"sigma":.002}},{"id":"model","operation":"optics.reflectance","parameters":{"wavelength_nm":w,"thickness_nm":120}}]}
        result=run_spec(s,r)
        self.assertAlmostEqual(result["outputs"]["fit"]["fit"]["theta"][0],120,places=4)
        self.assertEqual(result["operations"]["fit"]["version"],"1")
    def test_cycle(self):
        r=standard_registry();r.register(Operation("identity","1",lambda p:p))
        with self.assertRaises(ValueError):run_spec({"schema_version":1,"steps":[{"id":"a","operation":"identity","parameters":{"x":{"$ref":"a"}}}]},r)
    def test_missing(self):
        with self.assertRaises(ValueError):run_spec({"schema_version":1,"steps":[{"id":"a","operation":"optics.fit","parameters":{"x":{"$ref":"missing"}}}]},standard_registry())
    def test_ode(self):
        result=scipy_ode(lambda t,y:-y,[1],[0,1,2])
        np.testing.assert_allclose(np.array(result["states"])[:,0],np.exp(-np.arange(3)),rtol=1e-7)
    def test_numpy(self):
        self.assertEqual(numpy_model(lambda x:np.asarray(x)*2)({"x":[1,2]}),[2,4])
