"""Predict NYC 311 closure time for new service requests.

Turns raw request rows (the same columns as ``nyc311_2025_trimmed.csv``) into exactly the features
built in notebook 03, then applies the final LightGBM models saved by notebook 07:

* a median model  -> point prediction
* a 10th-percentile and a 90th-percentile model -> a "likely range"

Usage
-----
>>> from src.predictor import ClosureTimePredictor
>>> p = ClosureTimePredictor()
>>> p.predict(pd.DataFrame([{"created_date": "2025-11-15 23:10:42", "agency": "NYPD",
...                          "complaint_type": "Noise - Residential", ...}]))
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import MODELS_DIR

FINAL_DIR = MODELS_DIR / "final"

CAT_COLS = ["agency", "complaint_type", "descriptor", "descriptor_2", "location_type",
            "incident_zip", "address_type", "borough", "community_board", "council_district",
            "police_precinct", "open_data_channel_type"]

# columns a caller can provide; only created_date + the categoricals that are known are needed
INPUT_COLS = ["created_date"] + CAT_COLS + ["latitude", "longitude"]


# ------------------------------------------------------------------ cleaning (same as notebook 01)
def clean_input(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the notebook-01 cleaning rules to raw request rows.

    Missing columns are added as empty, dates and coordinates are parsed, invalid ZIP codes become
    missing, and empty categories become "Unknown" ("None" for descriptor_2), exactly as in training.
    """
    df = raw.copy()
    for c in INPUT_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["created_date"] = pd.to_datetime(df["created_date"], errors="raise")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce").astype("float64")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce").astype("float64")
    # NYC ZIP codes have 5 digits and start with 1; anything else (typos, other states) -> missing
    zip_ = df["incident_zip"].astype("string").str.strip().str[:5]
    df["incident_zip"] = zip_.where(zip_.str.fullmatch(r"1\d{4}", na=False))
    # numbers typed without leading zero / as int (e.g. council_district 5 -> "05")
    cd = df["council_district"].astype("string").str.strip()
    df["council_district"] = cd.where(~cd.str.fullmatch(r"\d", na=False), "0" + cd)
    df["descriptor_2"] = df["descriptor_2"].astype("string").str.strip().replace("", pd.NA).fillna("None")
    for c in CAT_COLS:
        df[c] = df[c].astype("string").str.strip().replace("", pd.NA).fillna("Unknown").astype(str)
    return df


# ------------------------------------------------------------------ artifact building (notebook 07)
def _lag_table(clean: pd.DataFrame, key: str, window: int, train_months: int = 8):
    """Lagged daily volume per key — identical to notebook 03 `lagged_volume`."""
    date = clean["created_date"].dt.normalize()
    all_days = pd.date_range(date.min(), date.max(), freq="D")
    daily = clean.assign(date=date).groupby([key, "date"]).size().unstack(key).reindex(all_days).fillna(0)
    lag = daily.shift(1).rolling(window, min_periods=window).sum()
    lag = lag.fillna(daily[daily.index.month <= train_months].mean() * window)
    # fallback for dates after the data ends: next-day value + average of the last 28 days
    nxt = daily.rolling(window, min_periods=1).sum().iloc[-1]          # value for the day after the last day
    recent = lag.iloc[-28:].mean()
    long = lag.stack().rename("value").reset_index()
    long.columns = ["date", "key", "value"]
    long["date"] = long["date"].astype("datetime64[ns]")
    return long, nxt.to_dict(), recent.to_dict()


def build_artifacts(clean: pd.DataFrame, spec: dict, out_dir: Path = FINAL_DIR) -> dict:
    """Save everything needed to rebuild features for new requests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    is_train = clean["created_date"].dt.month <= 8          # notebook 03 fitted these on Jan–Aug

    ag, ag_next, ag_recent = _lag_table(clean, "agency", 1)
    ag7, ag7_next, ag7_recent = _lag_table(clean, "agency", 7)       # added after the EDA (notebook 03)
    ct, ct_next, ct_recent = _lag_table(clean, "complaint_type", 7)
    ag.to_parquet(out_dir / "agency_volume_lag1.parquet", index=False)
    ag7.to_parquet(out_dir / "agency_volume_lag7.parquet", index=False)
    ct.to_parquet(out_dir / "complaint_volume_lag7.parquet", index=False)

    tr = clean[is_train]
    centroids = tr.groupby("borough")[["latitude", "longitude"]].median()
    city_center = tr[["latitude", "longitude"]].median()
    ok = tr.dropna(subset=["latitude", "longitude"])
    loc_key = ok["latitude"].round(4).astype(str) + "_" + ok["longitude"].round(4).astype(str)
    loc_key.value_counts().rename("count").rename_axis("key").reset_index() \
        .to_parquet(out_dir / "location_counts.parquet", index=False)

    meta = {
        "cat_cols": spec["cat_cols"], "num_cols": spec["num_cols"], "cat_levels": spec["cat_levels"],
        "centroids": centroids.to_dict("index"), "city_center": city_center.to_dict(),
        "volume_fallback": {"agency": {"next": ag_next, "recent": ag_recent},
                            "agency7": {"next": ag7_next, "recent": ag7_recent},
                            "complaint_type": {"next": ct_next, "recent": ct_recent}},
        "data_last_day": str(clean["created_date"].max().normalize().date()),
    }
    (out_dir / "predictor_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return meta


# ------------------------------------------------------------------ predictor
def readable_duration(hours: float) -> str:
    """Format a number of hours for people: 0.5 -> '30 min', 60 -> '2.5 days', 400 -> '2.4 weeks'."""
    if hours < 1:
        return f"{hours * 60:.0f} min"
    if hours < 48:
        return f"{hours:.1f} hours"
    if hours < 24 * 14:
        return f"{hours / 24:.1f} days"
    if hours < 24 * 60:
        return f"{hours / 168:.1f} weeks"
    return f"{hours / 730.5:.1f} months"


class ClosureTimePredictor:
    """Load the final models once, then call ``predict(df)`` on raw request rows.

    ``model_dir`` must contain the files written by notebook 07: three LightGBM models
    (median, 10th and 90th percentile), the lagged-volume tables, the location counts and
    ``predictor_meta.json`` (category lists, borough centres, fallbacks).
    """
    def __init__(self, model_dir: Path | str = FINAL_DIR, load_models: bool = True):
        import lightgbm as lgb
        d = Path(model_dir)
        if not (d / "predictor_meta.json").exists():
            raise FileNotFoundError(f"{d} has no saved predictor. Run notebooks/07_final_model_and_prediction.ipynb first.")
        self.meta = json.loads((d / "predictor_meta.json").read_text())
        self.models = ({q: lgb.Booster(model_file=str(d / f"lightgbm_{q}.txt")) for q in ("median", "q10", "q90")}
                       if load_models else {})
        self.info = json.loads((d / "model_info.json").read_text()) if (d / "model_info.json").exists() else {}
        self._ag = pd.read_parquet(d / "agency_volume_lag1.parquet")
        self._ag7 = pd.read_parquet(d / "agency_volume_lag7.parquet")
        self._ct = pd.read_parquet(d / "complaint_volume_lag7.parquet")
        loc = pd.read_parquet(d / "location_counts.parquet")
        self._loc = pd.Series(loc["count"].values, index=loc["key"].values)
        # category text -> integer code, using the training-period lists (unseen values -> 0 = "Other")
        self._maps = {c: {lvl: i for i, lvl in enumerate(levels)} for c, levels in self.meta["cat_levels"].items()}

    # -- features (same as notebook 03)
    def _volume(self, df, key, table, name):
        """Look up a lagged workload feature (requests per agency/complaint type before that day).

        Dates inside the data use the saved daily table. For later dates the value falls back to the
        day-after-the-data value or the average of the last 28 days; keys never seen get the median.
        """
        date = df["created_date"].dt.normalize().astype("datetime64[ns]")
        table = table.assign(date=table["date"].astype("datetime64[ns]"))
        m = df[[key]].assign(date=date.values).merge(
            table.rename(columns={"key": key}), on=["date", key], how="left")["value"].values
        fb = self.meta["volume_fallback"][name]
        last = pd.Timestamp(self.meta["data_last_day"])
        out = pd.Series(m, index=df.index, dtype="float64")
        miss = out.isna()
        if miss.any():
            day_after = date == last + pd.Timedelta(days=1)
            nxt = df[key].map(fb["next"]); rec = df[key].map(fb["recent"])
            med = float(np.median(list(fb["recent"].values())))
            out[miss] = np.where(day_after[miss], nxt[miss], rec[miss])
            out = out.fillna(med)                       # key never seen
        return out.values

    def build_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw rows -> the 32 model features, in the same order and types as in notebook 03."""
        from pandas.tseries.holiday import USFederalHolidayCalendar
        df = clean_input(raw)
        cd = df["created_date"]
        f = pd.DataFrame(index=df.index)
        # --- time features: calendar parts, weekend / business-hours / holiday flags
        f["hour"] = cd.dt.hour
        f["dow"] = cd.dt.dayofweek
        month = cd.dt.month
        f["day_of_month"] = cd.dt.day
        f["is_weekend"] = (f["dow"] >= 5).astype("int8")
        f["is_business_hours"] = ((f["dow"] < 5) & f["hour"].between(9, 16)).astype("int8")
        hol = USFederalHolidayCalendar().holidays(cd.min().normalize(), cd.max().normalize() + pd.Timedelta(days=1))
        f["is_holiday"] = cd.dt.normalize().isin(hol).astype("int8")
        f["created_on_exact_minute"] = (cd.dt.second == 0).astype("int8")
        # cyclical sin/cos encoding so 23:00 sits next to 00:00 and December next to January
        for col, s, period in [("hour", f["hour"], 24), ("dow", f["dow"], 7), ("month", month, 12)]:
            f[f"{col}_sin"] = np.sin(2 * np.pi * s / period)
            f[f"{col}_cos"] = np.cos(2 * np.pi * s / period)
        # --- workload features (lagged, so they are known when the request is created)
        f["agency_volume_prev_day"] = self._volume(df, "agency", self._ag, "agency")
        f["agency_volume_prev_7d"] = self._volume(df, "agency", self._ag7, "agency7")
        f["complaint_volume_prev_7d"] = self._volume(df, "complaint_type", self._ct, "complaint_type")

        # --- location: fill missing coordinates with the borough centre (+ flag), count repeat hotspots
        lat, lon = df["latitude"].copy(), df["longitude"].copy()
        f["latlon_missing"] = lat.isna().astype("int8")
        cen, cc = self.meta["centroids"], self.meta["city_center"]
        lat = lat.fillna(df["borough"].map({b: v["latitude"] for b, v in cen.items()})).fillna(cc["latitude"])
        lon = lon.fillna(df["borough"].map({b: v["longitude"] for b, v in cen.items()})).fillna(cc["longitude"])
        f["latitude"], f["longitude"] = lat, lon
        key = lat.round(4).astype(str) + "_" + lon.round(4).astype(str)
        f["location_freq"] = np.log1p(key.map(self._loc).fillna(0).values)
        f.loc[f["latlon_missing"] == 1, "location_freq"] = 0

        # --- categorical columns as integer codes (LightGBM treats them as categories)
        for c in self.meta["cat_cols"]:
            f[c] = df[c].map(self._maps[c]).fillna(0).astype("int32")
        X = f[self.meta["cat_cols"] + self.meta["num_cols"]].copy()
        for c in self.meta["num_cols"]:
            X[c] = X[c].astype("float32")
        return X

    def unknown_levels(self, raw: pd.DataFrame) -> dict:
        """Which inputs were not recognised (they are treated as 'Other')."""
        df = clean_input(raw)
        out = {}
        for c in self.meta["cat_cols"]:
            bad = sorted(set(df.loc[~df[c].isin(self._maps[c]), c]) - {"Unknown"})
            if bad:
                out[c] = bad
        return out

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = self.build_features(raw)
        p50 = self.models["median"].predict(X)
        p10 = self.models["q10"].predict(X)
        p90 = self.models["q90"].predict(X)
        lo = np.minimum(np.minimum(p10, p90), p50)
        hi = np.maximum(np.maximum(p10, p90), p50)
        h = np.expm1(p50).clip(min=0)
        out = pd.DataFrame({
            "predicted_hours": h.round(2),
            "likely_low_hours": np.expm1(lo).clip(min=0).round(2),
            "likely_high_hours": np.expm1(hi).clip(min=0).round(2),
        }, index=raw.index)
        out["predicted"] = [readable_duration(v) for v in out["predicted_hours"]]
        out["likely_range"] = [f"{readable_duration(a)} – {readable_duration(b)}"
                               for a, b in zip(out["likely_low_hours"], out["likely_high_hours"])]
        return out
