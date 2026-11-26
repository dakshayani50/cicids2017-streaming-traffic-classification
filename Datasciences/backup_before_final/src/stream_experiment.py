"""First online-learning milestone: chronological, prequential evaluation."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from river import forest, tree


LABEL_NAMES = {"label", "class", "target"}
TIME_NAMES = {"timestamp", "flow start time", "starttime"}
IDENTIFIER_NAMES = {
    "flow id", "src ip", "source ip", "dst ip", "destination ip",
    "src port", "source port", "dst port", "destination port",
    "timestamp", "flow start time", "starttime"
}


def load_csvs(folder: str) -> pd.DataFrame:
    paths = sorted(Path(folder).glob("*.csv"))
    if not paths:
        raise SystemExit(f"No .csv files found in {folder!r}. Add CICIDS2017 CSV files first.")
    frames = []
    for path in paths:
        print(f"Reading {path.name} ...")
        df = pd.read_csv(path, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        # Drop repeated column names after trimming whitespace.
        df = df.loc[:, ~df.columns.duplicated()]
        frames.append(df)
    data = pd.concat(frames, ignore_index=True, sort=False)
    data.columns = [str(c).strip() for c in data.columns]
    data = data.loc[:, ~data.columns.duplicated()]
    return data


def make_model(name: str):
    if name == "ht":
        return tree.HoeffdingTreeClassifier()
    if name == "hat":
        return tree.HoeffdingAdaptiveTreeClassifier()
    if name == "arf":
        return forest.ARFClassifier(n_models=10, seed=42)
    raise ValueError(f"Unknown model: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="Folder containing CICIDS2017 CSV files")
    parser.add_argument("--model", choices=["ht", "hat", "arf"], default="ht")
    parser.add_argument("--label", default=None, help="Label column; auto-detected if omitted")
    parser.add_argument("--timestamp", default=None, help="Timestamp column; auto-detected if omitted")
    parser.add_argument("--max-rows", type=int, default=None, help="Debug only: process at most this many rows")
    parser.add_argument("--out", default="results/stream_result.json")
    args = parser.parse_args()

    data = load_csvs(args.data)
    lower_to_original = {c.lower(): c for c in data.columns}
    label_col = args.label or next((lower_to_original[n] for n in LABEL_NAMES if n in lower_to_original), None)
    time_col = args.timestamp or next((lower_to_original[n] for n in TIME_NAMES if n in lower_to_original), None)

    if not label_col or label_col not in data.columns:
        raise SystemExit(f"Could not identify label column. Available columns: {list(data.columns)}")
    if not time_col or time_col not in data.columns:
        raise SystemExit(
            "Could not identify a timestamp column. Pass --timestamp COLUMN after checking your dataset; "
            "chronological replay is required by the project design."
        )

    data[label_col] = data[label_col].astype("string").str.strip()
    data = data.dropna(subset=[label_col])
    data[time_col] = pd.to_datetime(data[time_col], errors="coerce", dayfirst=False)
    bad_time = int(data[time_col].isna().sum())
    data = data.dropna(subset=[time_col]).sort_values(time_col, kind="mergesort").reset_index(drop=True)
    if args.max_rows:
        data = data.head(args.max_rows).copy()

    excluded = {label_col, time_col}
    for col in data.columns:
        if col.lower() in IDENTIFIER_NAMES:
            excluded.add(col)

    candidate_cols = [c for c in data.columns if c not in excluded]
    numeric = data[candidate_cols].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    feature_cols = [c for c in numeric.columns if numeric[c].notna().any()]
    numeric = numeric[feature_cols]

    if not feature_cols:
        raise SystemExit("No numeric feature columns remain after cleaning. Inspect the dataset audit.")

    # Median imputation is fitted only on the first training segment in a later milestone.
    # For this first streaming baseline, missing/non-finite values are replaced with zero.
    numeric = numeric.fillna(0.0)
    labels = data[label_col].astype(str).tolist()
    model = make_model(args.model)

    correct = 0
    seen = 0
    total_predict_seconds = 0.0
    process = psutil.Process()
    peak_rss_mb = process.memory_info().rss / (1024 * 1024)
    start = time.perf_counter()

    print(f"Rows to process: {len(data):,}")
    print(f"Label column: {label_col} | Timestamp: {time_col}")
    print(f"Numeric features: {len(feature_cols)}")
    print(f"Excluded/non-numeric columns: {len(data.columns) - len(feature_cols) - 1}")
    print("Processing in timestamp order: predict first, then learn.")

    for i, (row, y) in enumerate(zip(numeric.to_dict(orient="records"), labels), start=1):
        t0 = time.perf_counter()
        prediction = model.predict_one(row)
        total_predict_seconds += time.perf_counter() - t0

        if prediction is not None and prediction == y:
            correct += 1
        seen += 1

        # Learn only after recording the prediction for this row.
        model.learn_one(row, y)

        if i % 5000 == 0:
            rss_mb = process.memory_info().rss / (1024 * 1024)
            peak_rss_mb = max(peak_rss_mb, rss_mb)
            print(f"Processed {i:,}/{len(data):,} | prequential accuracy={correct / seen:.4f} | RSS={rss_mb:.1f} MB")

    elapsed = time.perf_counter() - start
    rss_mb = process.memory_info().rss / (1024 * 1024)
    peak_rss_mb = max(peak_rss_mb, rss_mb)
    result = {
        "status": "debug_or_initial_run_not_final_research_result",
        "model": args.model,
        "label_column": label_col,
        "timestamp_column": time_col,
        "rows_processed": seen,
        "rows_dropped_missing_timestamp": bad_time,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "prequential_accuracy": correct / seen if seen else None,
        "correct_predictions": correct,
        "predict_latency_mean_ms": (total_predict_seconds / seen * 1000) if seen else None,
        "throughput_flows_per_second_including_learning": seen / elapsed if elapsed else None,
        "elapsed_seconds": elapsed,
        "rss_at_end_mb": rss_mb,
        "peak_sampled_rss_mb": peak_rss_mb,
        "max_rows_debug_limit": args.max_rows,
        "notes": [
            "Prediction was made before learning from the same row.",
            "This starter currently reports overall accuracy only.",
            "Missing/non-finite numeric feature values were filled with zero.",
            "This is not the full final experiment: no ADWIN ablation, macro-F1, per-class recall, delayed labels, or batch baseline yet.",
            "RSS is process resident memory sampled during execution, not an isolated measurement of model-only memory."
        ]
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n--- Initial run summary ---")
    print(f"Prequential accuracy: {result['prequential_accuracy']:.4f}")
    print(f"Mean prediction latency: {result['predict_latency_mean_ms']:.4f} ms")
    print(f"Throughput incl. learning: {result['throughput_flows_per_second_including_learning']:.1f} flows/s")
    print(f"Peak sampled process RSS: {peak_rss_mb:.1f} MB")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
