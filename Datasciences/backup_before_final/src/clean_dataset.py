
"""Clean CICIDS2017 CSV files and generate a cleaning report."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="data_cleaned")
    parser.add_argument("--report", default="results/cleaning_report.json")
    args = parser.parse_args()

    paths = sorted(Path(args.data).glob("*.csv"))
    if not paths:
        raise SystemExit(f"No CSV files found in {args.data!r}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"files": [], "total_rows_before": 0,
              "total_rows_removed": 0, "total_rows_after": 0}

    for path in paths:
        print(f"Cleaning {path.name} ...")

        output_path = out_dir / path.name
        info = {
            "file": path.name,
            "rows_before": 0,
            "empty_rows_removed": 0,
            "rows_after": 0,
            "label_counts": {},
            "missing_values": {},
        }

        first_chunk = True

        # Process 100,000 rows at a time to limit memory usage.
        for chunk in pd.read_csv(
            path, encoding="cp1252", chunksize=100_000, low_memory=False
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            info["rows_before"] += len(chunk)

            empty_rows = chunk.isna().all(axis=1).sum()
            info["empty_rows_removed"] += int(empty_rows)
            chunk = chunk.dropna(how="all")

            # Count remaining missing values for the cleaning report.
            for col, count in chunk.isna().sum().items():
                info["missing_values"][col] = (
                    info["missing_values"].get(col, 0) + int(count)
                )

            # Record traffic labels without changing them.
            label_col = next(
                (c for c in chunk.columns
                 if c.lower() in {"label", "class", "target"}),
                None,
            )

            if label_col:
                counts = (
                    chunk[label_col].astype("string")
                    .fillna("<MISSING>").value_counts()
                )
                for label, count in counts.items():
                    info["label_counts"][str(label)] = (
                        info["label_counts"].get(str(label), 0) + int(count)
                    )

            # Write cleaned chunks without changing their row order.
            chunk.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )
            first_chunk = False
            info["rows_after"] += len(chunk)

        report["files"].append(info)
        report["total_rows_before"] += info["rows_before"]
        report["total_rows_removed"] += info["empty_rows_removed"]
        report["total_rows_after"] += info["rows_after"]

        print(
            f"  Before: {info['rows_before']:,} | "
            f"Removed: {info['empty_rows_removed']:,} | "
            f"After: {info['rows_after']:,}"
        )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nCleaning complete!")
    print(f"Total rows before: {report['total_rows_before']:,}")
    print(f"Empty rows removed: {report['total_rows_removed']:,}")
    print(f"Total rows after: {report['total_rows_after']:,}")
    print(f"Cleaned files: {out_dir}")
    print(f"Cleaning report: {report_path}")


if __name__ == "__main__":
    main()
