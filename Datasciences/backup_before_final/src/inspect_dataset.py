
"""Basic audit of CSV files before modelling CICIDS2017."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="Folder containing CSV files")
    parser.add_argument("--out", default="results/dataset_audit.json")
    args = parser.parse_args()

    paths = sorted(Path(args.data).glob("*.csv"))
    if not paths:
        raise SystemExit(f"No .csv files found in {args.data!r}. Add CICIDS2017 CSV files first.")

    report = {"files": [], "combined_rows": 0, "label_counts": {}, "columns": []}
    combined_labels = {}

    for path in paths:
        print(f"Auditing {path.name} ...")

        df = pd.read_csv(path, low_memory=False, encoding="cp1252")
        df.columns = [str(c).strip() for c in df.columns]

        # Remove rows where every column is empty; the original CSV stays unchanged.
        df = df.dropna(how="all")

        labels = {}
        label_col = next((c for c in df.columns if c.lower() in {"label", "class", "target"}), None)

        if label_col:
            counts = df[label_col].astype("string").fillna("<MISSING>").value_counts(dropna=False)
            labels = {str(k): int(v) for k, v in counts.items()}

            for key, value in labels.items():
                combined_labels[key] = combined_labels.get(key, 0) + value

        timestamp_col = next((c for c in df.columns if c.lower() in {"timestamp", "flow start time", "starttime"}), None)

        file_info = {
            "file": path.name,
            "rows": int(len(df)),
            "columns_count": int(len(df.columns)),
            "columns": list(map(str, df.columns)),
            "label_column": label_col,
            "label_counts": labels,
            "timestamp_column": timestamp_col,
            "missing_values_top_20": {
                str(k): int(v)
                for k, v in df.isna().sum().sort_values(ascending=False).head(20).items()
                if v
            },
        }

        report["files"].append(file_info)
        report["combined_rows"] += int(len(df))

        for col in df.columns:
            if col not in report["columns"]:
                report["columns"].append(col)

        del df

    report["label_counts"] = combined_labels

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nWrote audit to: {out}")
    print(f"CSV files: {len(paths)} | Rows across files: {report['combined_rows']:,}")
    print("Label counts:")

    for label, count in sorted(combined_labels.items()):
        print(f"  {label}: {count:,}")


if __name__ == "__main__":
    main()
