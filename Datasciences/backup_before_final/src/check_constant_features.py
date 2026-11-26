from pathlib import Path
import pandas as pd

folder = Path("data_cleaned")
skip = {
    "Flow ID", "Source IP", "Destination IP",
    "Timestamp", "Label"
}

files = sorted(folder.glob("*.csv"))
distinct_values = {}

for path in files:
    print("Checking:", path.name)

    for chunk in pd.read_csv(
        path, chunksize=100000,
        encoding="cp1252", low_memory=False
    ):
        chunk.columns = [str(c).strip() for c in chunk.columns]

        for col in chunk.columns:
            if col in skip:
                continue

            if col not in distinct_values:
                distinct_values[col] = set()

            # Keep at most two distinct numeric values.
            if len(distinct_values[col]) < 2:
                values = pd.to_numeric(
                    chunk[col], errors="coerce"
                ).dropna().unique()

                for value in values:
                    distinct_values[col].add(value.item()
                                             if hasattr(value, "item")
                                             else value)
                    if len(distinct_values[col]) >= 2:
                        break

constant = [
    col for col, values in distinct_values.items()
    if len(values) <= 1
]

print("\nFeatures checked:", len(distinct_values))
print("Constant or entirely missing features:", constant)
print("Count:", len(constant))
