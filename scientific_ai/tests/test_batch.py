import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from optiqai.batch import evaluate_batch
from optiqai.models import reflectance


class BatchTests(unittest.TestCase):
    def test_batch_groups_tolerance_and_missing_sample(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            wavelength = np.linspace(450, 850, 80)
            with (base / "test.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("wavelength_nm", "reflectance"))
                writer.writerows(zip(wavelength, reflectance(wavelength, 120)))
            sample = {"id": "one", "csv": "test.csv", "sigma": 0.002, "reference_nm": 120}
            manifest = {
                "n_film": 1.46, "n_substrate": 3.5, "min_nm": 80, "max_nm": 160,
                "initial_nm": 110, "tolerance_nm": 0.5,
                "samples": [
                    dict(sample, batch="A"),
                    dict(sample, batch="B", reference_nm=124),
                    dict(sample, batch="B", id="two", csv="missing.csv"),
                ],
            }
            path = base / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = evaluate_batch(path)
            self.assertEqual([row["status"] for row in report["samples"]],
                             ["pass", "outside_tolerance", "error"])
            self.assertEqual(report["batches"]["B"]["samples"], 2)
            self.assertAlmostEqual(report["batches"]["B"]["mae_nm"], 4)
            self.assertFalse(report["passed"])
