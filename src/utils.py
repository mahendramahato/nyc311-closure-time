"""Shared paths, metrics and helpers used by every notebook."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The trimmed CSV lives in the sibling "data" folder:
#   Intro to Data Science/
#     data/nyc311_2025_trimmed.csv
#     nyc311-closure-time/   <- this repo
RAW_CSV = PROJECT_ROOT.parent / "data" / "nyc311_2025_trimmed.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
PRED_DIR = RESULTS_DIR / "predictions"

for _d in (PROCESSED_DIR, MODELS_DIR, FIG_DIR, RESULTS_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "log_hours"          # model target: log1p(closure hours)
TARGET_HOURS = "closure_hours"  # human-readable target


# ---------------------------------------------------------------- metrics
def regression_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    """Metrics on both the log scale (what the model optimises) and in hours
    (what a person cares about)."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)
    err_log = y_pred_log - y_true_log
    ss_res = np.sum(err_log ** 2)
    ss_tot = np.sum((y_true_log - y_true_log.mean()) ** 2)

    h_true = np.expm1(y_true_log)
    h_pred = np.clip(np.expm1(y_pred_log), 0, None)
    abs_h = np.abs(h_pred - h_true)
    # "within 2x": prediction is between half and double the real time
    ratio = np.log1p(h_pred) - np.log1p(h_true)
    return {
        "R2_log": float(1 - ss_res / ss_tot),
        "RMSE_log": float(np.sqrt(np.mean(err_log ** 2))),
        "MAE_log": float(np.mean(np.abs(err_log))),
        "MAE_hours": float(abs_h.mean()),
        "MedAE_hours": float(np.median(abs_h)),
        "Within_2x_pct": float(np.mean(np.abs(ratio) <= np.log(2)) * 100),
    }


def slug(name: str) -> str:
    """File-system safe name: 'LightGBM (refit Jan-Oct)' -> 'lightgbm_refit_jan_oct'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save_results(name: str, metrics_by_split: dict, train_seconds: float, extra: dict | None = None) -> None:
    out = {"model": name, "train_seconds": round(train_seconds, 1), **metrics_by_split}
    if extra:
        out["extra"] = extra
    path = RESULTS_DIR / f"{slug(name)}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved -> {path.relative_to(PROJECT_ROOT)}")


def save_test_predictions(name: str, y_pred_log: np.ndarray) -> None:
    pd.DataFrame({"pred_log": np.asarray(y_pred_log, dtype="float32")}).to_parquet(
        PRED_DIR / f"{slug(name)}.parquet", index=False
    )


def metrics_table(results: dict) -> pd.DataFrame:
    """results = {"val": {...}, "test": {...}} -> tidy DataFrame for display."""
    return pd.DataFrame(results).T.round(3)


# ---------------------------------------------------------------- plotting
# Fixed categorical order (colorblind-validated); color follows the entity, never its rank.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MAIN = PALETTE[0]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def set_plot_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })


def save_fig(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png")


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0
        print(f"took {self.seconds:.1f}s")


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")


def load_feature_spec() -> dict:
    return json.loads((PROCESSED_DIR / "feature_spec.json").read_text())
