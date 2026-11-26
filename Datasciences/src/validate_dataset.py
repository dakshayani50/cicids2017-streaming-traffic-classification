
"""Validate data quality in the cleaned CICIDS2017 dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_cleaned")
    parser.add_argument("--out", default="results/data_quality_report.json")
    args = parser.parse_args()

    paths = sorted(Path(args.data).glob("*.csv"))
    if not paths:
        raise SystemExit(f"No CSV files found in {args.data!r}")

    report = {"files": [], "schemas_consistent": True}
    reference_columns = None

    for path in paths:
        print(f"Checking {path.name} ...")

        info = {
            "file": path.name,
            "rows_checked": 0,
            "missing_values": {},
            "invalid_numeric_values": {},
            "infinite_values": {},
            "duplicate_rows_within_chunks": 0,
            "label_counts": {},
            "labels_with_extra_whitespace": {},
            "columns": [],
        }

        for chunk in pd.read_csv(
            path, chunksize=100_000, encoding="cp1252", low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            chunk = chunk.dropna(how="all")

            columns = list(chunk.columns)
            if not info["columns"]:
                info["columns"] = columns

            if reference_columns is None:
                reference_columns = columns
            elif set(columns) != set(reference_columns):
                report["schemas_consistent"] = False

            info["rows_checked"] += len(chunk)

            # Count missing cells.
            for col, count in chunk.isna().sum().items():
                info["missing_values"][col] = (
                    info["missing_values"].get(col, 0) + int(count)
                )

            # Check exact duplicate rows within each chunk.
            info["duplicate_rows_within_chunks"] += int(
                chunk.duplicated().sum()
            )

            # Check labels without changing their original values.
            label_col = next(
                (c for c in columns
                 if c.lower() in {"label", "class", "target"}),
                None,
            )

            if label_col:
                labels = chunk[label_col].dropna().astype(str)

                for label, count in labels.value_counts().items():
                    info["label_counts"][label] = (
                        info["label_counts"].get(label, 0) + int(count)
                    )

                spaced = labels[labels != labels.str.strip()]
                for label, count in spaced.value_counts().items():
                    info["labels_with_extra_whitespace"][label] = (
                        info["labels_with_extra_whitespace"].get(label, 0)
                        + int(count)
                    )

            # Check numeric features, excluding labels and timestamps.
            for col in columns:
                if col.lower() in {
                    "label", "class", "target", "timestamp",
                    "flow start time", "starttime"
                }:
                    continue

                original = chunk[col]
                numeric = pd.to_numeric(original, errors="coerce")

                invalid = int((original.notna() & numeric.isna()).sum())
                infinite = int(np.isinf(numeric.dropna()).sum())

                if invalid:
                    info["invalid_numeric_values"][col] = (
                        info["invalid_numeric_values"].get(col, 0) + invalid
                    )

                if infinite:
                    info["infinite_values"][col] = (
                        info["infinite_values"].get(col, 0) + infinite
                    )

        report["files"].append(info)

        print(f"  Rows checked: {info['rows_checked']:,}")
        print(f"  Columns: {len(info['columns'])}")
        print(f"  Missing-value columns: {len(info['missing_values'])}")
        print(f"  Columns with invalid numeric values: "
              f"{len(info['invalid_numeric_values'])}")
        print(f"  Columns with infinite values: {len(info['infinite_values'])}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nValidation complete!")
    print(f"Files checked: {len(paths)}")
    print(f"Column schemas consistent: {report['schemas_consistent']}")
    print(f"Report saved to: {out}")
    print("Note: duplicate counts cover rows within individual chunks only.")


if __name__ == "__main__":
    main()
