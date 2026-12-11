"""Tests for the closure-time predictor.

Run either way from the repo root:
    python tests/test_predict.py
    pytest tests/
Needs the saved model in models/final/ (created by notebooks/07_final_model_and_prediction.ipynb).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predictor import ClosureTimePredictor, readable_duration  # noqa: E402

P = ClosureTimePredictor()


def request(**kw):
    """One realistic request (a Brooklyn noise complaint); keyword arguments override fields."""
    base = dict(created_date="2025-11-15 23:10:42", agency="NYPD", complaint_type="Noise - Residential",
                descriptor="Loud Music/Party", descriptor_2="", location_type="Residential Building/House",
                incident_zip="11226", address_type="ADDRESS", borough="BROOKLYN", community_board="14 BROOKLYN",
                council_district="40", police_precinct="Precinct 70", latitude=40.6453, longitude=-73.9580,
                open_data_channel_type="MOBILE")
    base.update(kw)
    return pd.DataFrame([base])


def test_single_request_gives_sensible_output():
    """A prediction is positive and lies inside its own likely range."""
    out = P.predict(request())
    row = out.iloc[0]
    assert row["predicted_hours"] > 0
    assert row["likely_low_hours"] <= row["predicted_hours"] <= row["likely_high_hours"]
    assert isinstance(row["predicted"], str) and isinstance(row["likely_range"], str)


def test_noise_complaint_faster_than_heat_complaint():
    """Sanity check from the EDA: NYPD noise closes much faster than an HPD heat complaint."""
    noise = P.predict(request())["predicted_hours"].iloc[0]
    heat = P.predict(request(agency="HPD", complaint_type="HEAT/HOT WATER", descriptor="ENTIRE BUILDING",
                             descriptor_2="NO HEAT", location_type="RESIDENTIAL BUILDING",
                             created_date="2025-12-02 08:30:15"))["predicted_hours"].iloc[0]
    assert noise < heat, (noise, heat)


def test_missing_fields_and_unseen_values_are_handled():
    """Missing columns and brand-new categories must not crash and must be reported."""
    df = pd.DataFrame([{"created_date": "2026-03-01 12:00:00", "complaint_type": "Something Brand New"}])
    out = P.predict(df)
    assert np.isfinite(out["predicted_hours"]).all()
    assert "complaint_type" in P.unknown_levels(df)


def test_example_files_predict():
    """Both example CSVs in examples/ run end to end."""
    for f in ["sample_requests.csv", "test_requests_with_actual.csv"]:
        df = pd.read_csv(ROOT / "examples" / f, dtype=str, keep_default_na=False, na_values=[""])
        out = P.predict(df)
        assert len(out) == len(df)
        assert (out["predicted_hours"] > 0).all()


def test_real_requests_reasonable_accuracy():
    """On the 25 real Nov–Dec requests in examples/, at least 40% of predictions are within 2× of the truth."""
    df = pd.read_csv(ROOT / "examples" / "test_requests_with_actual.csv", dtype=str)
    pred = P.predict(df)["predicted_hours"].values
    actual = df["actual_closure_hours"].astype(float).values
    within_2x = np.mean(np.abs(np.log1p(pred) - np.log1p(actual)) <= np.log(2))
    assert within_2x >= 0.4, within_2x      # model scores ~64% within 2x on all Nov–Dec requests


def test_readable_duration():
    """Hours are formatted as minutes, hours or days as expected."""
    assert readable_duration(0.5) == "30 min"
    assert readable_duration(5) == "5.0 hours"
    assert readable_duration(72) == "3.0 days"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
