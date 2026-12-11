"""Build the project's input file, ../data/nyc311_2025_trimmed.csv, from raw NYC 311 data.

The raw data is the NYC Open Data dataset "311 Service Requests from 2010 to Present"
(https://data.cityofnewyork.us/d/erm2-nwe9). It has 44 columns; this script keeps the 18 columns the
project uses (see README, "Step 0 – Column selection") and only requests created in 2025.

Accepted inputs (pass one or more paths):
  * monthly Parquet exports, e.g. ../data/nyc311_all/2025_01.parquet ... 2025_12.parquet
  * CSV exports downloaded from the NYC Open Data website or its API
    (column names may be the API names, e.g. ``created_date``, or the website names, e.g. ``Created Date``)

Usage (from the repo root):
  python scripts/prepare_data.py ../data/nyc311_all/2025_*.parquet
  python scripts/prepare_data.py my_311_export.csv --out ../data/nyc311_2025_trimmed.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# The 18 columns kept for the project, in the order of nyc311_2025_trimmed.csv.
# The 26 dropped columns are leakage (resolution text/date), duplicates (agency_name, park_borough,
# state-plane x/y, location, city), almost empty (taxi_*, bridge_highway_*, vehicle_type, ...) or
# free-text street details (incident_address, street_name, cross streets, landmark, bbl).
KEEP = ["unique_key", "created_date", "closed_date", "status", "agency", "complaint_type", "descriptor",
        "descriptor_2", "location_type", "incident_zip", "address_type", "borough", "community_board",
        "council_district", "police_precinct", "latitude", "longitude", "open_data_channel_type"]

DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "nyc311_2025_trimmed.csv"


def to_api_name(col: str) -> str:
    """'Created Date' -> 'created_date' (website export names to API names)."""
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def read_one(path: Path) -> pd.DataFrame:
    """Read one Parquet/CSV file, keeping only the 18 project columns, all as text.

    Everything is read as text on purpose: ZIP codes like 07030 must keep their leading zero, and
    notebook 01 converts each column to its proper type itself.
    """
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    df = df.rename(columns={c: to_api_name(c) for c in df.columns})
    missing = [c for c in KEEP if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    return df[KEEP].astype("string")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="Parquet or CSV files with raw 311 requests")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output CSV (default: {DEFAULT_OUT})")
    ap.add_argument("--year", default="2025", help="keep requests created in this year (default 2025)")
    args = ap.parse_args()

    parts = []
    for p in args.inputs:
        df = read_one(p)
        # created_date looks like "2025-01-31T23:59:48.000" (API) or "01/31/2025 11:59:48 PM" (website):
        # parse it only to filter by year; the original text is written out unchanged.
        year = pd.to_datetime(df["created_date"], errors="coerce", format="mixed").dt.year
        df = df[year == int(args.year)]
        print(f"{p.name}: {len(df):,} rows created in {args.year}")
        parts.append(df)

    out = pd.concat(parts, ignore_index=True).drop_duplicates("unique_key")   # files may overlap
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out):,} rows x {out.shape[1]} columns -> {args.out}")


if __name__ == "__main__":
    main()
