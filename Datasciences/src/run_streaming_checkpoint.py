#!/usr/bin/env python3
"""Checkpointed, immediate-label HAT prequential experiment for CICIDS2017."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import time
from pathlib import Path

import psutil
from river import tree
from sklearn.metrics import accuracy_score, f1_score, recall_score

LABEL_CANDIDATES = {"label", "class", "target"}
ID_COLS = {
    "flow id", "src ip", "source ip", "dst ip", "destination ip",
    "src port", "source port", "dst port", "destination port",
    "timestamp", "flow start time", "starttime", "__sort_ts",
}


def numeric_value(value):
    if value is None or value == "":
        return 0.0
    try:
        number = float(value)
        return number if math.isfinite(number) else 0.0
    except (ValueError, TypeError):
        return 0.0


def atomic_pickle(path: Path, obj):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("wb") as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    temp_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_prepared/chronological.csv")
    parser.add_argument("--out-dir", default="results/hat_checkpoint")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="0 means all rows; otherwise total rows to process")
    parser.add_argument("--checkpoint-every", type=int, default=100000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Missing data file: {data_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "hat_delay0.checkpoint.pkl"
    result_path = out_dir / "hat_delay0.json"

    if args.checkpoint_every < 1:
        raise SystemExit("--checkpoint-every must be at least 1")

    with data_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
    label_col = next(
        (column for column in fields
         if column.lower().strip() in LABEL_CANDIDATES),
        None,
    )
    if label_col is None:
        raise SystemExit("Could not find a Label/Class/Target column.")

    excluded = {label_col}
    for column in fields:
        if column.lower().strip() in ID_COLS:
            excluded.add(column)
    feature_cols = [
        column for column in fields
        if column not in excluded and column != "__source_order"
    ]

    if args.resume:
        if not checkpoint_path.exists():
            raise SystemExit(f"No checkpoint to resume: {checkpoint_path}")
        with checkpoint_path.open("rb") as handle:
            state = pickle.load(handle)
        if state["data_path"] != str(data_path.resolve()):
            raise SystemExit("Checkpoint belongs to a different data file.")
        if state["feature_cols"] != feature_cols or state["label_col"] != label_col:
            raise SystemExit("CSV columns differ from the checkpoint.")
        model = state["model"]
        rows_consumed = state["rows_consumed"]
        seen = state["seen"]
        y_true = state["y_true"]
        y_pred = state["y_pred"]
        correct = state["correct"]
        pred_seconds = state["pred_seconds"]
        learn_seconds = state["learn_seconds"]
        elapsed_before = state["elapsed_seconds"]
        peak_rss = state["peak_rss_mb"]
        print(f"Resuming after {rows_consumed:,} CSV rows "
              f"({seen:,} labelled flows).", flush=True)
    else:
        if checkpoint_path.exists():
            raise SystemExit(
                f"Checkpoint already exists: {checkpoint_path}\n"
                "Use --resume to continue it, or choose a new --out-dir."
            )
        model = tree.HoeffdingAdaptiveTreeClassifier(
            max_size=100,
            memory_estimate_period=100000,
            stop_mem_management=False,
            remove_poor_attrs=True,
            seed=42,
        )
        rows_consumed = 0
        seen = 0
        y_true, y_pred = [], []
        correct = 0
        pred_seconds = 0.0
        learn_seconds = 0.0
        elapsed_before = 0.0
        peak_rss = 0.0
        print("Starting a new HAT run.", flush=True)

    process = psutil.Process(os.getpid())
    run_started = time.perf_counter()
    last_checkpoint_seen = seen

    def save_checkpoint():
        nonlocal peak_rss
        current_rss = process.memory_info().rss / 1048576
        peak_rss = max(peak_rss, current_rss)
        state = {
            "data_path": str(data_path.resolve()),
            "feature_cols": feature_cols,
            "label_col": label_col,
            "model": model,
            "rows_consumed": rows_consumed,
            "seen": seen,
            "y_true": y_true,
            "y_pred": y_pred,
            "correct": correct,
            "pred_seconds": pred_seconds,
            "learn_seconds": learn_seconds,
            "elapsed_seconds": elapsed_before + (time.perf_counter() - run_started),
            "peak_rss_mb": peak_rss,
        }
        atomic_pickle(checkpoint_path, state)
        print(f"Checkpoint saved at {seen:,} labelled flows "
              f"({current_rss:.0f} MB RSS).", flush=True)

    with data_path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        for row_index, row in enumerate(reader, start=1):
            if row_index <= rows_consumed:
                continue

            rows_consumed = row_index
            label = (row.get(label_col) or "").strip()
            if not label:
                continue

            features = {column: numeric_value(row.get(column))
                        for column in feature_cols}

            start = time.perf_counter()
            prediction = model.predict_one(features)
            pred_seconds += time.perf_counter() - start

            seen += 1
            if prediction is not None:
                prediction = str(prediction)
                y_true.append(label)
                y_pred.append(prediction)
                correct += int(prediction == label)

            start = time.perf_counter()
            model.learn_one(features, label)
            learn_seconds += time.perf_counter() - start

            if seen % 100000 == 0:
                rss = process.memory_info().rss / 1048576
                peak_rss = max(peak_rss, rss)
                current_accuracy = correct / max(1, len(y_true))
                print(f"hat: {seen:,} rows | acc={current_accuracy:.4f} "
                      f"| RSS={rss:.0f} MB", flush=True)

            if seen - last_checkpoint_seen >= args.checkpoint_every:
                save_checkpoint()
                last_checkpoint_seen = seen

            if args.max_rows and seen >= args.max_rows:
                break

    elapsed = elapsed_before + (time.perf_counter() - run_started)
    accuracy = accuracy_score(y_true, y_pred) if y_true else None
    macro_f1 = f1_score(y_true, y_pred, average="macro",
                        zero_division=0) if y_true else None
    labels = sorted(set(y_true) | set(y_pred))
    recalls = (recall_score(y_true, y_pred, labels=labels, average=None,
                            zero_division=0) if y_true else [])

    # Save a final checkpoint before writing the result JSON.
    save_checkpoint()

    completed = not args.max_rows or seen >= args.max_rows
    result = {
        "model": "hat",
        "label_delay_flows": 0,
        "rows_seen": seen,
        "csv_rows_consumed": rows_consumed,
        "predictions_scored": len(y_true),
        "labels_learned": seen,
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
        "prequential_accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_recall": {
            str(label): float(value) for label, value in zip(labels, recalls)
        },
        "correct_predictions": correct,
        "mean_prediction_latency_ms": pred_seconds / max(1, seen) * 1000,
        "throughput_flows_per_second_including_learning":
            seen / max(elapsed, 1e-12),
        "prediction_seconds": pred_seconds,
        "learning_seconds": learn_seconds,
        "elapsed_seconds": elapsed,
        "peak_sampled_process_rss_mb": peak_rss,
        "hat_settings": {
            "max_size_mb": 100,
            "memory_estimate_period": 100000,
            "stop_mem_management": False,
            "remove_poor_attrs": True,
            "seed": 42,
        },
        "experiment_status": "completed" if completed else "partial_test",
        "limitations": [
            "Numeric features only; missing, infinite and non-numeric values map to zero.",
            "Immediate labels: each flow is learned immediately after its prediction.",
            "This is prequential evaluation on the supplied chronological dataset, "
            "not an independent unseen-dataset test.",
            "HAT memory settings differ from the original failed run and are "
            "recorded above.",
        ],
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {result_path} | accuracy={accuracy} | macro-F1={macro_f1}",
          flush=True)
    if completed:
        print("Run reached its requested row limit or the end of the dataset.",
              flush=True)
    else:
        print("Partial test saved. Use --resume with the same --out-dir to continue.",
              flush=True)


if __name__ == "__main__":
    main()
