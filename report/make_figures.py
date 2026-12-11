"""Make the three compact figures used in the final report (report/figures/*.pdf).

Run from the repo root after notebooks 01-06 have been executed:
    python report/make_figures.py
Inputs: data/processed/clean.parquet (notebook 01) and reports/results/*.csv (notebook 06).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# one ink colour for data, one accent for the highlighted bar, grey for text and guides
INK, ACCENT, GREY = "#2B5C8A", "#D9822B", "#5F6B7A"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": "#222222",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# short bucket names so the five x labels fit side by side
SHORT = {"<1 h": "< 1 h", "1–24 h": "1–24 h", "1–7 days": "1–7 d", "1–4 weeks": "1–4 wk", "> 4 weeks": "> 4 wk"}
W = 3.35  # one column of the two-column report, in inches


def fig_monthly():
    """Median closure time per month, with the train / validation / test periods marked."""
    df = pd.read_parquet(ROOT / "data" / "processed" / "clean.parquet", columns=["created_date", "closure_hours"])
    med = df.groupby(df["created_date"].dt.month)["closure_hours"].median()
    fig, ax = plt.subplots(figsize=(W - 0.3, 1.75))
    for (a, b, label) in [(0.5, 8.5, "Train"), (8.5, 10.5, "Validation"), (10.5, 12.5, "Test")]:
        label = "Val." if label == "Validation" else label
        ax.axvspan(a, b, color="#EEF2F6" if label != "Validation" else "#F7F7F7", zorder=0)
        ax.text((a + b) / 2, med.max() * 1.12, label, ha="center", va="bottom", fontsize=7, color=GREY)
    ax.bar(med.index, med.values, color=INK, width=0.7, zorder=2)
    for m, v in med.items():
        ax.text(m, v + 0.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6, color="#222222")
    ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_ylim(0, med.max() * 1.3)
    ax.set_ylabel("median hours to close")
    fig.savefig(OUT / "monthly_median.pdf")


def fig_shap():
    """Top-10 features by mean |SHAP| of the final model."""
    s = pd.read_csv(ROOT / "reports" / "results" / "shap_feature_importance.csv", index_col=0).iloc[:, 0]
    s = s.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(W - 1.0, 1.9))   # leave room for the long feature names
    ax.barh(s.index.str.replace("_", " "), s.values, color=INK, height=0.6)
    for i, v in enumerate(s.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=6, color="#222222")
    ax.set_xlabel("mean |SHAP value| (log hours)")
    ax.set_xlim(0, s.max() * 1.15)
    fig.savefig(OUT / "shap_top10.pdf")


def fig_buckets():
    """Share of predictions within 2x of the truth, by actual closure-time bucket (best single model)."""
    b = pd.read_csv(ROOT / "reports" / "results" / "best_model_error_by_bucket.csv")
    col = [c for c in b.columns if c.endswith("within 2x %")][0]
    fig, ax = plt.subplots(figsize=(W - 0.3, 1.6))
    colors = [ACCENT if v == b[col].min() else INK for v in b[col]]
    ax.bar(range(len(b)), b[col], color=colors, width=0.6)
    for i, (v, sh) in enumerate(zip(b[col], b["share_%"])):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7, color="#222222")
    ax.set_xticks(range(len(b)), [f"{SHORT.get(x, x)}\n({s:.0f}%)" for x, s in zip(b["bucket"], b["share_%"])], fontsize=6.5)
    ax.set_xlabel("actual closure time (share of test requests)")
    ax.set_ylim(0, 85)
    ax.set_ylabel("% within 2× of actual")
    fig.savefig(OUT / "within2x_by_bucket.pdf")


if __name__ == "__main__":
    fig_monthly(); fig_shap(); fig_buckets()
    print("saved:", sorted(p.name for p in OUT.iterdir()))
