# Reproducing the S150 single-channel experiment

## Recompute the comparison from saved predictions

Run from this directory with Python 3.11+ and NumPy. The result archive
contains both models' logits, the paired analysis code, the training logs and
the freeze records. Extract to a fresh directory before rerunning the analysis.

```bash
s150_reanalysis=$(mktemp -d)
python -m zipfile -e S150_gray_results.zip "$s150_reanalysis"
(
  cd "$s150_reanalysis"
  sha256sum -c SHA256SUMS
  cp comparison_s150.csv original_comparison.csv
  rm comparison_s150.csv
  OPENBLAS_NUM_THREADS=2 python scripts/compare.py
  diff --strip-trailing-cr original_comparison.csv comparison_s150.csv
)
```

The comparison first calculates outcomes for individual predictions and then
averages outcomes within each instance. Group bootstrap intervals are based on
10,000 resamples of the paired receiver scenes. NumPy and BLAS differences can
affect the last digits of floating-point values.

## Retrain and evaluate on the original server

Use the original dataset, frozen Protocol B manifest and CUDA Python
environment. The launcher checks those inputs against the baseline and
creates a new directory.

```bash
s150_output_root=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 /myfile/envs/clsipc_air_ship_20261129/bin/python -u \
  ./run_s150_gray.zip --out-root "$s150_output_root"
```

Use `--help` for dataset and manifest overrides. Archive contents and model
results from this run can be checked against the corresponding files in the
published result archive.
