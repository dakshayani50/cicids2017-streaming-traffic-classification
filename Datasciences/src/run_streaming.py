#!/usr/bin/env python3
"""Memory-bounded prequential streaming experiments for CICIDS2017."""
from __future__ import annotations
import argparse, csv, json, math, time, os
from collections import Counter, deque
from pathlib import Path
import numpy as np
import psutil
from river import tree, forest, drift
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

LABEL_CANDIDATES = {"label", "class", "target"}
TIME_CANDIDATES = {"__sort_ts", "timestamp", "flow start time", "starttime"}
ID_COLS = {"flow id","src ip","source ip","dst ip","destination ip","src port",
           "source port","dst port","destination port","timestamp","flow start time",
           "starttime","__sort_ts"}

def model_factory(name):
    if name == "ht": return tree.HoeffdingTreeClassifier()
    if name == "hat": return tree.HoeffdingAdaptiveTreeClassifier()
    if name == "arf": return forest.ARFClassifier(n_models=10, seed=42)
    if name == "ht_adwin": return tree.HoeffdingTreeClassifier()
    raise ValueError(name)

def numeric_value(s):
    if s is None or s == "": return 0.0
    try:
        x = float(s)
        return x if math.isfinite(x) else 0.0
    except (ValueError, TypeError): return 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_prepared/chronological.csv")
    ap.add_argument("--out-dir", default="results/streaming")
    ap.add_argument("--models", nargs="+", default=["ht","hat","arf","ht_adwin"],
                    choices=["ht","hat","arf","ht_adwin"])
    ap.add_argument("--max-rows", type=int, default=0, help="0 means all rows")
    ap.add_argument("--delay", type=int, default=0, help="fixed label delay in number of flows")
    ap.add_argument("--adwin-delta", type=float, default=0.002)
    ap.add_argument("--progress-every", type=int, default=50000)
    args = ap.parse_args()
    path = Path(args.data)
    if not path.exists(): raise SystemExit(f"Missing {path}. Run prepare_chronological.py first.")
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        label_col = next((c for c in fields if c.lower().strip() in LABEL_CANDIDATES), None)
        if not label_col: raise SystemExit("Could not find Label column.")
        excluded = {label_col}
        for c in fields:
            if c.lower().strip() in ID_COLS: excluded.add(c)
        feature_cols = [c for c in fields if c not in excluded and c != "__source_order"]
        # Streaming one model at a time prevents multiple models competing for RAM.
        for model_name in args.models:
            print(f"\n=== {model_name} | delay={args.delay} ===", flush=True)
            model = model_factory(model_name)
            detector = drift.ADWIN(delta=args.adwin_delta) if model_name == "ht_adwin" else None
            pending = deque()
            y_true, y_pred = [], []
            per_class = Counter()
            seen = trained = correct = 0
            pred_seconds = learn_seconds = 0.0
            proc = psutil.Process(os.getpid())
            peak_rss = proc.memory_info().rss / 1048576
            started = time.perf_counter()
            # Reopen for each model; the merged file is globally chronological.
            with path.open("r", newline="", encoding="utf-8") as src:
                rows = csv.DictReader(src)
                for row in rows:
                    y = (row.get(label_col) or "").strip()
                    if not y: continue
                    x = {c: numeric_value(row.get(c)) for c in feature_cols}
                    t0 = time.perf_counter()
                    pred = model.predict_one(x)
                    pred_seconds += time.perf_counter() - t0
                    seen += 1
                    if pred is not None:
                        y_true.append(y); y_pred.append(str(pred))
                        per_class[y] += 1
                        correct += int(str(pred) == y)
                    # Delayed labels: enqueue this observation; only learn after delay
                    # subsequent flows. Evaluation is still against its own prediction.
                    pending.append((x, y, pred))
                    if len(pending) > args.delay:
                        old_x, old_y, old_pred = pending.popleft()
                        t1 = time.perf_counter()
                        model.learn_one(old_x, old_y)
                        learn_seconds += time.perf_counter() - t1
                        trained += 1
                        if detector is not None and old_pred is not None:
                            detector.update(float(str(old_pred) != old_y))
                            if detector.drift_detected:
                                model = tree.HoeffdingTreeClassifier()
                    if args.max_rows and seen >= args.max_rows: break
                    if seen % args.progress_every == 0:
                        rss = proc.memory_info().rss / 1048576
                        peak_rss = max(peak_rss, rss)
                        print(f"{model_name}: {seen:,} rows | acc={correct/max(1,len(y_true)):.4f} | RSS={rss:.0f} MB", flush=True)
            # Flush delayed labels at end; those labels arrive after the observation stream.
            while pending:
                old_x, old_y, _ = pending.popleft()
                t1=time.perf_counter(); model.learn_one(old_x, old_y); learn_seconds += time.perf_counter()-t1
                trained += 1
            elapsed = time.perf_counter()-started
            acc = accuracy_score(y_true, y_pred) if y_true else None
            macro = f1_score(y_true, y_pred, average="macro", zero_division=0) if y_true else None
            labels = sorted(set(y_true) | set(y_pred))
            recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0) if y_true else []
            result = {
                "model": model_name, "label_delay_flows": args.delay,
                "rows_seen": seen, "predictions_scored": len(y_true), "labels_learned": trained,
                "feature_count": len(feature_cols), "feature_columns": feature_cols,
                "prequential_accuracy": acc, "macro_f1": macro,
                "per_class_recall": {str(k): float(v) for k,v in zip(labels, recalls)},
                "correct_predictions": correct,
                "mean_prediction_latency_ms": pred_seconds/max(1,seen)*1000,
                "throughput_flows_per_second_including_learning": seen/max(elapsed,1e-12),
                "prediction_seconds": pred_seconds, "learning_seconds": learn_seconds,
                "elapsed_seconds": elapsed, "peak_sampled_process_rss_mb": peak_rss,
                "adwin_delta": args.adwin_delta if detector is not None else None,
                "experiment_status": "completed" if seen else "no_rows",
                "limitations": [
                    "Numeric features only; missing, infinite and non-numeric values map to zero.",
                    "ht_adwin resets the Hoeffding Tree when ADWIN detects an error-rate change.",
                    "HAT and ARF use their own built-in adaptation mechanisms; they are not the external-ADWIN ablation.",
                    "Fixed delay is measured in subsequent flows; labels are flushed after the final prediction.",
                    "This is prequential evaluation on the supplied dataset, not an independent unseen-dataset test."
                ]
            }
            outfile = outdir / f"{model_name}_delay{args.delay}.json"
            outfile.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Saved {outfile} | accuracy={acc} | macro-F1={macro}", flush=True)
if __name__ == "__main__": main()
