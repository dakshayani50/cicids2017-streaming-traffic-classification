#!/usr/bin/env python3
"""Full-dataset, memory-conscious stratified Random Forest benchmark."""

import csv
import gc
import json
import math
import time
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score


DATA = Path("data_prepared/chronological.csv")
OUT = Path("results/batch_random_forest_full.json")
WORK = Path("results/batch_full_work")


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else 0.0
    except (ValueError, TypeError):
        return 0.0


def main():
    WORK.mkdir(parents=True, exist_ok=True)

    # Pass 1: count every class and identify the feature columns.
    print("Pass 1/2: scanning all dataset rows...", flush=True)
    counts = Counter()

    with DATA.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        label_col = next(
            c for c in fields
            if c.lower().strip() in {"label", "class", "target"}
        )
        excluded = {
            label_col, "__sort_ts", "__source_order", "Timestamp",
            "Flow ID", "Src IP", "Dst IP", "Source IP",
            "Destination IP", "Src Port", "Dst Port"
        }
        features = [c for c in fields if c not in excluded]

        for row in reader:
            label = (row.get(label_col) or "").strip()
            if label:
                counts[label] += 1

    classes = sorted(counts)
    total = sum(counts.values())
    if total == 0:
        raise SystemExit("No labelled rows found.")

    print(f"Rows: {total:,} | Classes: {len(classes)} | Features: {len(features)}")
    for label in classes:
        print(f"  {label}: {counts[label]:,}")

    if min(counts.values()) < 2:
        raise SystemExit("A class has fewer than two records; cannot stratify.")

    class_to_id = {name: i for i, name in enumerate(classes)}
    x_path = WORK / "features.dat"
    y_path = WORK / "labels.dat"

    # Disk-backed arrays: avoid holding the complete feature matrix in RAM.
    X = np.memmap(
        x_path, dtype="float32", mode="w+", shape=(total, len(features))
    )
    y = np.memmap(y_path, dtype="int16", mode="w+", shape=(total,))

    # Pass 2: write all records into the disk-backed arrays.
    print("\nPass 2/2: preparing all records...", flush=True)
    written = 0

    with DATA.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get(label_col) or "").strip()
            if not label:
                continue

            X[written] = [num(row.get(c)) for c in features]
            y[written] = class_to_id[label]
            written += 1

            if written % 500000 == 0:
                print(f"Prepared {written:,}/{total:,}", flush=True)

    if written != total:
        raise RuntimeError(f"Expected {total} rows but prepared {written}.")

    X.flush()
    y.flush()

    # Stratified split across the complete dataset.
    print("\nCreating stratified 70:30 split...", flush=True)
    indices = np.arange(total)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=y
    )
    del indices
    gc.collect()

    print(f"Training rows: {len(train_idx):,}")
    print(f"Testing rows:  {len(test_idx):,}")

    # Load only the training portion into RAM.
    print("\nTraining Random Forest (30 trees)...", flush=True)
    X_train = np.asarray(X[train_idx], dtype=np.float32)
    y_train = np.asarray(y[train_idx], dtype=np.int16)

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=20,
        min_samples_leaf=5,
        max_samples=0.5,
        bootstrap=True,
        random_state=42,
        n_jobs=1,
        class_weight="balanced_subsample",
        max_features="sqrt"
    )

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    del X_train, y_train
    gc.collect()

    # Predict on the complete held-out test partition.
    print("\nPredicting test records...", flush=True)
    X_test = np.asarray(X[test_idx], dtype=np.float32)
    y_test = np.asarray(y[test_idx], dtype=np.int16)

    start = time.perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = time.perf_counter() - start

    all_labels = np.arange(len(classes))
    recalls = recall_score(
        y_test, predictions,
        labels=all_labels, average=None, zero_division=0
    )

    result = {
        "model": "sklearn.RandomForestClassifier",
        "experiment": "full_dataset_stratified_batch_benchmark",
        "experiment_status": "completed",
        "rows_used": int(total),
        "rows_train": int(len(train_idx)),
        "rows_test": int(len(test_idx)),
        "features_count": len(features),
        "class_counts_full_dataset": dict(counts),
        "test_class_counts": {
            classes[int(k)]: int(v)
            for k, v in zip(*np.unique(y_test, return_counts=True))
        },
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(
            y_test, predictions,
            labels=all_labels, average="macro", zero_division=0
        )),
        "per_class_recall": {
            name: float(value)
            for name, value in zip(classes, recalls)
        },
        "trees": 30,
        "max_depth": 20,
        "min_samples_leaf": 5,
        "bootstrap_fraction_per_tree": 0.5,
        "n_jobs": 1,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "split": "70:30 stratified random split over all labelled rows",
        "random_seed": 42,
        "preprocessing": "Non-finite, missing and non-numeric feature values mapped to zero."
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nFINAL RESULTS")
    print(json.dumps(result, indent=2))

    # Remove only this experiment's temporary memory-mapped arrays.
    del X, y, X_test, y_test, predictions, model
    gc.collect()
    x_path.unlink(missing_ok=True)
    y_path.unlink(missing_ok=True)
    print("\nTemporary arrays removed. Results saved to:", OUT)


if __name__ == "__main__":
    main()
