import unittest,tempfile
from pathlib import Path
import numpy as np
from optiqai.registry import defaults,ModelSpec
from optiqai.learning import benchmark
from optiqai.instruments import SimulatedSpectrometer,read_spectrum

class EcosystemTests(unittest.TestCase):
    def test_registry(self):
        r=defaults()
        self.assertEqual(len(r.catalog()),4)
        self.assertTrue(callable(r.resolve("reflectance")))
        with self.assertRaises(KeyError):r.resolve("unknown")
        with self.assertRaises(ValueError):r.register(ModelSpec("reflectance","2",lambda:0,""))
    def test_learning(self):
        r=benchmark(seed=42,train_count=128,test_count=16)
        self.assertTrue(r["synthetic"])
        self.assertLess(r["surrogate_mae_nm"],r["constant_mae_nm"])
        self.assertLess(r["classical_mae_nm"],1)
    def test_instrument(self):
        a=SimulatedSpectrometer(120)
        w=np.linspace(450,850,16)
        np.testing.assert_array_equal(a.acquire(w).values,a.acquire(w).values)
    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.csv"
            p.write_text("wavelength_nm,reflectance\n"+"\n".join(f"{450+i},0.2" for i in range(8)))
            w,m=read_spectrum(p,.002)
            self.assertEqual(w.size,8);self.assertEqual(m.values[0],.2)

if __name__=="__main__":unittest.main()
