#!/usr/bin/env python
"""Predict how long NYC 311 service requests will take to close.

Run from the repo root (after notebook 07 has saved the model to models/final/).

1) From a CSV file (same columns as nyc311_2025_trimmed.csv; extra columns are ignored):
       python predict.py examples/sample_requests.csv
       python predict.py examples/test_requests_with_actual.csv --output my_predictions.csv

2) One request typed on the command line (fields you leave out are treated as unknown):
       python predict.py --created "2025-12-02 08:30:15" --agency HPD --complaint-type "HEAT/HOT WATER" \
                         --descriptor "ENTIRE BUILDING" --borough BRONX --zip 10468

3) See valid values for a column:
       python predict.py --list complaint_type
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.predictor import ClosureTimePredictor, INPUT_COLS  # noqa: E402

FIELDS = {  # CLI flag -> column
    "created": "created_date", "agency": "agency", "complaint_type": "complaint_type",
    "descriptor": "descriptor", "descriptor_2": "descriptor_2", "location_type": "location_type",
    "zip": "incident_zip", "address_type": "address_type", "borough": "borough",
    "community_board": "community_board", "council_district": "council_district",
    "police_precinct": "police_precinct", "channel": "open_data_channel_type",
    "lat": "latitude", "lon": "longitude",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_csv", nargs="?", help="CSV with one request per row")
    ap.add_argument("-o", "--output", help="where to save predictions (default: <input>_predictions.csv)")
    ap.add_argument("--list", metavar="COLUMN", help="print the values the model knows for a column")
    for flag in FIELDS:
        ap.add_argument(f"--{flag.replace('_', '-')}", dest=flag)
    args = ap.parse_args()

    predictor = ClosureTimePredictor()          # loads the three LightGBM models from models/final/

    # --list: show the valid values of one column and stop

    if args.list:
        levels = predictor.meta["cat_levels"].get(args.list)
        if levels is None:
            sys.exit(f"unknown column '{args.list}'. Choose from: {', '.join(predictor.meta['cat_cols'])}")
        print("\n".join(l for l in levels if l != "Other"))
        return

    # read the requests: either a CSV file or one request built from the command-line flags
    if args.input_csv:
        df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, na_values=[""])
    else:
        row = {col: getattr(args, flag) for flag, col in FIELDS.items() if getattr(args, flag) is not None}
        if "created_date" not in row:
            ap.error("give an input CSV, or at least --created and --complaint-type")
        df = pd.DataFrame([row])

    info = predictor.info
    if info:
        print(f"Model: {info.get('model')}, trained on {info.get('trained_on_months')}")

    if "created_date" not in df.columns:
        sys.exit("input needs a 'created_date' column (e.g. 2025-11-15 23:10:42)")

    # warn about category values the model never saw in training (usually a spelling difference)
    unknown = predictor.unknown_levels(df)
    if unknown:
        print("\nNote - values the model has not seen (treated as 'Other'; check spelling with --list):")
        for c, vals in unknown.items():
            print(f"  {c}: {vals[:5]}{' ...' if len(vals) > 5 else ''}")

    # predict: median estimate + 10th/90th-percentile likely range, in hours and in readable text
    pred = predictor.predict(df)
    show_cols = [c for c in ["created_date", "agency", "complaint_type", "descriptor", "borough"] if c in df.columns]
    result = pd.concat([df.drop(columns=[c for c in pred.columns if c in df.columns]), pred], axis=1)

    view = pd.concat([df[show_cols], pred[["predicted", "likely_range"]]], axis=1)
    # if the true closure time is known (e.g. test requests), score the predictions
    if "actual_closure_hours" in df.columns:
        actual = pd.to_numeric(df["actual_closure_hours"], errors="coerce")
        within = np.abs(np.log1p(pred["predicted_hours"]) - np.log1p(actual)) <= np.log(2)
        in_range = (actual >= pred["likely_low_hours"]) & (actual <= pred["likely_high_hours"])
        view["actual_hours"] = actual.round(1)
        view["within_2x"] = within
        result["within_2x"] = within
        result["actual_in_likely_range"] = in_range

    with pd.option_context("display.max_rows", 200, "display.width", 220, "display.max_colwidth", 30):
        print()
        print(view.to_string(index=False))

    if "actual_closure_hours" in df.columns:
        err = (pred["predicted_hours"] - actual).abs()
        print(f"\nRequests: {len(df)} | within 2x of actual: {within.mean():.0%} | "
              f"actual inside likely range: {in_range.mean():.0%} | median abs. error: {err.median():.1f} h")

    # save all input columns plus the predictions next to the input file
    if args.input_csv:
        out = Path(args.output) if args.output else Path(args.input_csv).with_name(Path(args.input_csv).stem + "_predictions.csv")
        result.to_csv(out, index=False)
        print(f"\nSaved {len(result)} predictions -> {out}")


if __name__ == "__main__":
    main()
