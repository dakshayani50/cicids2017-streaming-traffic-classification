# CICIDS2017 streaming traffic classification upgrade

## Safety
- Keep `backup_before_final/` and `data_cleaned/` unchanged.
- Preparation writes `data_prepared/chronological.csv` and temporary runs.
- Do not describe results as completed until the corresponding command finishes and its JSON exists.

## Setup (from project root)
```bash
python3 -m pip install -r requirements.txt
```
The supplied requirements should include `river`, `pandas`, `numpy`, `psutil`, `scikit-learn`.

## 1. Build the globally chronological replay file
```bash
python3 src/prepare_chronological.py --data data_cleaned --chunk-rows 50000
```
This uses day-first parsing and shifts hours 1–5 by +12 hours for CICIDS2017 afternoon sessions. It externally sorts chunks and performs a k-way merge. Original CSVs are not modified. It may need substantial free disk space for temporary sorted runs and the merged CSV.

## 2. Quick smoke test (do this first)
```bash
python3 src/run_streaming.py --models ht ht_adwin --max-rows 5000 --progress-every 1000 --out-dir results/smoke
python3 src/run_batch_baseline.py --max-rows 10000 --trees 20 --out results/batch_smoke.json
```
If these complete, proceed to full runs.

## 3. Streaming model runs
Run one at a time to control RAM:
```bash
python3 src/run_streaming.py --models ht --out-dir results/full
python3 src/run_streaming.py --models ht_adwin --out-dir results/full
python3 src/run_streaming.py --models hat --out-dir results/full
python3 src/run_streaming.py --models arf --out-dir results/full
```
Delayed labels (example: labels arrive 100 flows later):
```bash
python3 src/run_streaming.py --models ht ht_adwin --delay 100 --out-dir results/delay100
```
Repeat with delay values justified by the project design (e.g. 10, 100, 1000), and record them.

## 4. Batch baseline
```bash
python3 src/run_batch_baseline.py --max-rows 150000 --trees 100
```
This is a bounded, chronological 70/30 train/test baseline on the first 150,000 chronologically ordered rows. It is not a full-dataset batch baseline; report the sample limit honestly. Increase only if memory allows.

## Important methodological notes
- Streaming results use prequential predict-then-learn evaluation.
- `ht_adwin` is a Hoeffding Tree with an external ADWIN detector on prediction error; it resets the tree when drift is signalled.
- HAT and ARF have built-in drift adaptation and are reported separately.
- Delay is in number of flows, not seconds.
- Numeric-only features are used. Non-numeric/missing/infinite values map to 0. This is a simple baseline preprocessing policy, not a fitted imputer.
- This implementation does not yet produce drift-injection synthetic experiments, confidence intervals, or a separate held-out capture-day test. Do not claim those.
