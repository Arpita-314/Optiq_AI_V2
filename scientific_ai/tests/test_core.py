import unittest
import numpy as np
from optiqai import Measurement, evaluate, fit, choose_measurement, trace, reflectance, blur, ring_response
from optiqai.demo import run

class Tests(unittest.TestCase):
    def test_interface(self):
        self.assertAlmostEqual(reflectance([550],0)[0],((1-3.5)/(1+3.5))**2)
    def test_energy(self):
        r=reflectance(np.linspace(400,900,100),120)
        self.assertTrue(np.all((r>=0)&(r<=1)))
    def test_fit(self):
        w=np.linspace(450,850,200)
        model=lambda t:reflectance(w,t[0])
        f=fit(model,Measurement(model([120]),.002),[100],([50],[200]))
        self.assertAlmostEqual(f["theta"][0],120,places=5)
    def test_rank_deficiency(self):
        f=fit(lambda t:np.full(5,sum(t)),Measurement(np.ones(5),1),[.2,.2],([-2,-2],[2,2]))
        self.assertFalse(f["identifiable_local"])
    def test_noise(self):
        with self.assertRaises(ValueError): Measurement([1],0)
    def test_shape(self):
        with self.assertRaises(ValueError): evaluate(Measurement([1,2],1),[1])
    def test_planner(self):
        self.assertEqual(choose_measurement([[1]],[("low",[1],1,1),("high",[2],1,1)])[0][0],"high")
    def test_trace(self):
        self.assertEqual(trace({"a":1,"b":2}),trace({"b":2,"a":1}))
    def test_psf(self):
        np.testing.assert_allclose(blur(np.ones((8,8)),2),1)
    def test_ring(self):
        self.assertAlmostEqual(ring_response([1550],1550,.3,.8)[0],.2)
    def test_demo(self):
        result=run()["payload"]
        self.assertTrue(result["synthetic"])
        self.assertLess(abs(result["thin_film"]["theta"][0]-120),1)
        self.assertLess(abs(result["ring"]["theta"][0]-1550.2),.03)

if __name__=="__main__": unittest.main()
