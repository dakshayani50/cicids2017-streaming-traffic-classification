# Real-Time Network Traffic Classification Using Streaming Machine Learning

Starter implementation for the CSD355 intermediate project.

## Current milestone

This starter establishes the reproducible data-audit and online-learning workflow. It is **not** a completed experiment and contains no fabricated results.

## Project structure

```text
streaming_traffic_project_starter/
├── data/                  # Put CICIDS2017 CSV files here (not committed to Git)
├── results/               # Generated audit and experiment outputs
├── src/
│   ├── __init__.py
│   ├── inspect_dataset.py
│   └── stream_experiment.py
├── .gitignore
└── requirements.txt
```

## 1. Set up on macOS

From this folder in Terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Add the dataset

Download CICIDS2017 from its official Canadian Institute for Cybersecurity source. Place the extracted CSV files inside `data/`. Do not commit the dataset to GitHub.

The scripts expect a label column such as `Label` and preferably a timestamp column such as `Timestamp`. Column names are normalized by trimming whitespace. Verify the audit output before running a full experiment.

## 3. Audit the CSV files first

```bash
python -m src.inspect_dataset --data data --out results/dataset_audit.json
```

The audit reports file names, row counts, columns, labels, missing values, and timestamp availability. It may take time and memory on the full dataset.

## 4. Run one online learner as a first proof of progress

```bash
python -m src.stream_experiment --data data --model ht --max-rows 20000 --out results/ht_debug.json
```

Start with a small debug run. Inspect the output and console messages before running the full dataset. Then try:

```bash
python -m src.stream_experiment --data data --model hat --max-rows 20000 --out results/hat_debug.json
python -m src.stream_experiment --data data --model arf --max-rows 20000 --out results/arf_debug.json
```

Remove `--max-rows` only after the small run is correct and you have checked available memory. Sorting all CSV rows chronologically currently requires loading them into memory.

## Methodological notes

- The online loop uses **predict first, then learn** (prequential/test-then-train).
- The script sorts by timestamp if a recognized timestamp column exists. If no timestamp is found, it stops rather than silently pretending the input is chronological.
- Identifiers and timestamp columns are excluded from predictors to reduce memorization/leakage.
- Only numeric feature columns are used in this first milestone; inspect the audit and log excluded columns.
- This first script reports overall prequential accuracy and resource/time measurements. It does **not** yet implement the complete report's macro-F1, per-class recall, ADWIN ablation, delayed labels, or frozen batch Random Forest comparison. Those are subsequent milestones.
- Do not compare debug-run scores as final scientific results. Record dataset version, selected files, parameters, run date, and commit hash for final experiments.
- The script uses a single pass through the sorted rows. The `--max-rows` option is for debugging only and can truncate the stream before later classes appear.
