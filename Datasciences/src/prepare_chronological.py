#!/usr/bin/env python3
"""Build a globally chronological replay file using bounded-memory external sorting."""
from __future__ import annotations
import argparse, csv, heapq, json, shutil, tempfile
from pathlib import Path
import pandas as pd

def corrected_timestamp(series):
    ts = pd.to_datetime(series.astype(str).str.strip(), dayfirst=True, errors="coerce")
    # CICIDS2017 files encode afternoon hours 1..5 as 1..5 PM.
    afternoon = ts.dt.hour.between(1, 5)
    return ts + pd.to_timedelta(afternoon.astype("int8") * 12, unit="h")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cleaned")
    ap.add_argument("--out", default="data_prepared/chronological.csv")
    ap.add_argument("--chunk-rows", type=int, default=50000)
    ap.add_argument("--timestamp", default="Timestamp")
    ap.add_argument("--label", default="Label")
    ap.add_argument("--work", default="data_prepared/sort_work")
    args = ap.parse_args()
    data_dir, out = Path(args.data), Path(args.out)
    files = sorted(data_dir.glob("*.csv"))
    if not files: raise SystemExit(f"No CSV files found in {data_dir}")
    work = Path(args.work)
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    run_paths, total, bad = [], 0, 0
    columns = None

    for file_no, path in enumerate(files, 1):
        print(f"[{file_no}/{len(files)}] sorting {path.name}", flush=True)
        for chunk_no, chunk in enumerate(pd.read_csv(path, encoding="utf-8", low_memory=False,
                                                     chunksize=args.chunk_rows)):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            chunk = chunk.loc[:, ~chunk.columns.duplicated()]
            if args.timestamp not in chunk or args.label not in chunk:
                raise SystemExit(f"Required columns missing in {path.name}")
            ts = corrected_timestamp(chunk[args.timestamp])
            invalid = int(ts.isna().sum()); bad += invalid
            chunk = chunk.loc[ts.notna()].copy()
            chunk["__sort_ts"] = ts.loc[ts.notna()].astype("int64").to_numpy()
            chunk["__source_order"] = range(total, total + len(chunk))
            chunk.sort_values(["__sort_ts", "__source_order"], kind="mergesort", inplace=True)
            chunk.drop(columns=["__source_order"], inplace=True)
            if columns is None: columns = list(chunk.columns)
            else:
                # Keep consistent input schema; missing columns are filled by concat semantics.
                for c in columns:
                    if c not in chunk: chunk[c] = pd.NA
                extra = [c for c in chunk.columns if c not in columns]
                if extra: raise SystemExit(f"Unexpected columns in {path.name}: {extra[:5]}")
                chunk = chunk[columns]
            run = work / f"run_{len(run_paths):05d}.csv"
            chunk.to_csv(run, index=False, quoting=csv.QUOTE_MINIMAL)
            run_paths.append(run)
            total += len(chunk)
            print(f"  chunk {chunk_no+1}: {len(chunk):,} valid rows", flush=True)

    # K-way merge sorted runs; rows are read one at a time, bounded by number of runs.
    out.parent.mkdir(parents=True, exist_ok=True)
    readers, heap = [], []
    out_tmp = out.with_suffix(out.suffix + ".tmp")
    try:
        for i, run in enumerate(run_paths):
            f = run.open("r", newline="", encoding="utf-8")
            reader = csv.DictReader(f)
            readers.append((f, reader))
            row = next(reader, None)
            if row is not None:
                heapq.heappush(heap, (int(row["__sort_ts"]), i, row))
        with out_tmp.open("w", newline="", encoding="utf-8") as dest:
            writer = csv.DictWriter(dest, fieldnames=columns)
            writer.writeheader()
            written = 0
            while heap:
                _, i, row = heapq.heappop(heap)
                writer.writerow(row); written += 1
                nxt = next(readers[i][1], None)
                if nxt is not None:
                    heapq.heappush(heap, (int(nxt["__sort_ts"]), i, nxt))
                if written % 250000 == 0:
                    print(f"  merged {written:,}/{total:,}", flush=True)
        out_tmp.replace(out)
    finally:
        for f, _ in readers: f.close()
    manifest = {
        "input_files": [p.name for p in files], "rows_written": total,
        "invalid_timestamps_dropped": bad, "timestamp_column": args.timestamp,
        "label_column": args.label, "timestamp_rule": "dayfirst=True; hours 1..5 shifted +12h",
        "output": str(out), "chunk_rows": args.chunk_rows,
        "note": "Original cleaned CSV files were not modified."
    }
    manifest_path = out.parent / "preparation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.rmtree(work)
    print(json.dumps(manifest, indent=2))
if __name__ == "__main__": main()
