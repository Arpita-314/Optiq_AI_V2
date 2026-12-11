# Thin-film batch pilot

Use one single-layer film and substrate combination for the first comparison. Ask the team for two historical batches, exported reflectance spectra, reference thicknesses and their method, calibration and units, film and substrate indices, expected thickness range, and an acceptable deviation agreed before reviewing results. Keep customer files on the customer's machine.

## Run the comparison

Each spectrum is a CSV with `wavelength_nm` and fractional `reflectance` columns. Prepare a manifest next to the files, using the same refractive indices and thickness bounds for both batches.

```json
{
  "n_film": 1.46,
  "n_substrate": 3.5,
  "min_nm": 80,
  "max_nm": 160,
  "initial_nm": 110,
  "tolerance_nm": 1,
  "samples": [
    {"batch": "A", "id": "01", "csv": "a01.csv", "sigma": 0.002, "reference_nm": 120},
    {"batch": "B", "id": "01", "csv": "b01.csv", "sigma": 0.002, "reference_nm": 125}
  ]
}
```

The example values illustrate the file format. Use a meaningful initial thickness, an instrument-specific noise estimate in reflectance units, and a tolerance based on the team's measurement needs.

```bash
python -m optiqai.batch manifest.json > batch-report.json
```

The report records batch counts and MAE, each sample's reference and fitted thickness, fit diagnostics, and content hashes. A failed, locally unidentifiable, or bound-active fit goes to review. Batch MAE covers eligible comparisons and the report gives counts so missing inputs remain visible. Exit status 1 means some samples did not pass. Review the report before drawing conclusions about agreement.

The current model assumes normal incidence and a lossless film with constant indices. Establish whether these assumptions apply before the pilot. Agreement with the team's existing fit measures comparability. Independent thickness measurements are needed to judge physical accuracy.

## Pilot offer

Run two historical batches against the team's baseline and deliver a batch report and rerun instructions. After reviewing exceptions together, have an engineer run the next batch without assistance. Record agreement, preparation and review time, and whether a second engineer can reproduce the run. Scope and price the pilot after identifying the film stack and how the team measures thickness.
