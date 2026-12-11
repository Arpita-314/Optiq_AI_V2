"""Compare batches of single-film spectra against supplied thickness references."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .core import fit, trace
from .instruments import read_spectrum
from .models import reflectance


def evaluate_batch(manifest_path):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected at least one sample")
    keys = [(sample["batch"], sample["id"]) for sample in samples]
    if any(not isinstance(value, str) or not value.strip() for key in keys for value in key):
        raise ValueError("Batch and sample IDs must be nonempty strings")
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate sample ID within a batch")

    settings = {key: float(manifest[key]) for key in (
        "n_film", "n_substrate", "min_nm", "max_nm", "initial_nm", "tolerance_nm",
    )}
    low, high, initial = (settings[key] for key in ("min_nm", "max_nm", "initial_nm"))
    if (not np.isfinite(list(settings.values())).all()
            or min(settings["n_film"], settings["n_substrate"], settings["tolerance_nm"]) <= 0
            or not 0 <= low < initial < high):
        raise ValueError("Invalid refractive indices, fit bounds, or tolerance")

    results = []
    groups = {}
    for sample, (batch, sample_id) in zip(samples, keys):
        row = {"batch": batch, "id": sample_id}
        results.append(row)
        groups.setdefault(batch, []).append(row)
        try:
            sigma = float(sample["sigma"])
            reference = float(sample["reference_nm"])
            if not np.isfinite(reference) or reference < 0:
                raise ValueError("Reference thickness must be finite and nonnegative")
            spectrum = path.parent / sample["csv"]
            row["csv_sha256"] = hashlib.sha256(spectrum.read_bytes()).hexdigest()
            wavelength, measurement = read_spectrum(spectrum, sigma)

            def model(theta):
                return reflectance(wavelength, theta[0], settings["n_film"], settings["n_substrate"])

            result = fit(model, measurement, [initial], ([low], [high]))
            delta = result["theta"][0] - reference
            review = (not result["success"] or not result["identifiable_local"]
                      or any(result["active_bounds"]))
            row.update({
                "status": "review" if review else (
                    "pass" if abs(delta) <= settings["tolerance_nm"] else "outside_tolerance"
                ),
                "reference_nm": reference,
                "thickness_nm": result["theta"][0],
                "delta_nm": delta,
                "fit": result,
            })
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            row.update(status="error", error=str(error))

    summaries = {}
    for name, rows in groups.items():
        errors = [abs(row["delta_nm"]) for row in rows
                  if row["status"] in {"pass", "outside_tolerance"}]
        summaries[name] = {
            "samples": len(rows),
            "compared": len(errors),
            "passed": sum(row["status"] == "pass" for row in rows),
            "mae_nm": mean(errors) if errors else None,
        }
    return {
        "protocol_version": 1,
        "package_version": version("optiqai-science"),
        "manifest_sha256": trace(manifest)["sha256"],
        "settings": settings,
        "batches": summaries,
        "samples": results,
        "passed": all(row["status"] == "pass" for row in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate_batch(args.manifest)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
