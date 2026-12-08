#!/usr/bin/env python3
"""Plot predicted and observed norms and the heat-only scaling diagnostic."""
import argparse
import csv
from pathlib import Path

import matplotlib  # noqa: E402
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results_dir", nargs="?", type=Path,
                    default=Path("outputs/balance"))
parser.add_argument("--input", type=Path, help="Explicit token_metrics.csv")
parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
args = parser.parse_args()
results_dir = args.results_dir

# ── Load token metrics ──────────────────────────────────────────────────────
with open(args.input or results_dir / "token_metrics.csv") as f:
    rows = list(csv.DictReader(f))

freqs = np.asarray([float(r["frequency"]) for r in rows], dtype=float)
obs = np.asarray([float(r["observed_norm"]) for r in rows], dtype=float)
pred = np.asarray([float(r.get("predicted_norm", "nan")) for r in rows], dtype=float)
v2 = np.asarray([float(r["V_tilde2"]) for r in rows], dtype=float)

mask_p = np.isfinite(obs) & np.isfinite(pred) & (pred > 0) & (obs > 0)
mask_v = np.isfinite(obs) & np.isfinite(v2) & (v2 > 0) & (obs > 0) & (freqs > 0)

# ── Regression helpers ──────────────────────────────────────────────────────
def log_log_fit(x, y):
    lx, ly = np.log(x), np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, intercept = np.linalg.lstsq(A, ly, rcond=None)[0]
    r = float(np.corrcoef(lx, ly)[0, 1])
    residual_rmse = float(np.sqrt(np.mean((ly - (slope * lx + intercept)) ** 2)))
    return slope, intercept, r, residual_rmse

def log_prediction_rmse(observed, predicted):
    """Prediction error against equality, without fitting a slope or intercept."""
    return float(np.sqrt(np.mean((np.log(predicted) - np.log(observed)) ** 2)))


slope_a, int_a, r_a, residual_rmse_a = log_log_fit(obs[mask_p], pred[mask_p])
prediction_rmse_a = log_prediction_rmse(obs[mask_p], pred[mask_p])
slope_b, int_b, r_b, _ = log_log_fit(v2[mask_v], obs[mask_v])

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "pdf.fonttype": 42,
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

fig = plt.figure(figsize=(12, 5.5))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1], wspace=0.3)

# ── Panel (a): predicted vs actual ──────────────────────────────────────────
ax1 = fig.add_subplot(gs[0])
logfreq = np.log10(freqs[mask_p])
sc1 = ax1.scatter(obs[mask_p], pred[mask_p], c=logfreq, cmap="viridis",
                  s=40, alpha=0.85, edgecolors="none")
cb1 = plt.colorbar(sc1, ax=ax1, shrink=0.85)
cb1.set_label("log10 token frequency", fontsize=12)

lo = min(obs[mask_p].min(), pred[mask_p].min()) * 0.85
hi = max(obs[mask_p].max(), pred[mask_p].max()) * 1.15
ax1.plot([lo, hi], [lo, hi], "k--", linewidth=0.9, alpha=0.4, label="y = x")
x_line = np.array([lo, hi])
ax1.plot(x_line, np.exp(int_a) * x_line ** slope_a, "r-", linewidth=1.5,
         label=f"gradient = {slope_a:.2f}")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("Observed norm $R$")
ax1.set_ylabel("Predicted norm $\\hat{R}$")
ax1.set_title("(a) Full balance equation prediction", fontsize=13)
ax1.legend(fontsize=10, loc="upper left")
ax1.text(0.95, 0.08,
         f"$r = {r_a:.3f}$\nFit residual RMSE (log) = {residual_rmse_a:.3f}"
         f"\nPrediction RMSE (log) = {prediction_rmse_a:.3f}\ngradient = {slope_a:.2f}",
         transform=ax1.transAxes, fontsize=9, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

# ── Panel (b): Ṽ² vs R (noise-dominated regime) ──────────────────────────────
ax2 = fig.add_subplot(gs[1])
x_v, y_v = v2[mask_v], obs[mask_v]
logfreq_v = np.log10(freqs[mask_v])

sc2 = ax2.scatter(x_v, y_v, c=logfreq_v, cmap="viridis",
                  s=40, alpha=0.85, edgecolors="none")
cb2 = plt.colorbar(sc2, ax=ax2, shrink=0.85)
cb2.set_label("log10 token frequency", fontsize=12)

x_lv = np.array([x_v.min() * 0.85, x_v.max() * 1.15])
# Theoretical: R ∝ (Ṽ²)^{1/4} → log(R) = 0.25·log(Ṽ²) + const
offset = np.mean(np.log(y_v) - 0.25 * np.log(x_v))
ax2.loglog(x_lv, np.exp(np.log(x_lv) * 0.25 + offset), "k--",
           linewidth=0.9, alpha=0.4, label="theoretical 0.25")
ax2.loglog(x_lv, np.exp(int_b) * x_lv ** slope_b, "r-", linewidth=1.5,
           label=f"gradient = {slope_b:.2f}")
ax2.set_xlabel(r"$\tilde{\mathcal{V}}^2$ (stochastic heating)")
ax2.set_ylabel("Observed norm $R$")
ax2.set_title(r"(b) $\tilde{\mathcal{V}}^2$ vs $R$", fontsize=13)
ax2.legend(fontsize=10, loc="upper left")
ax2.text(0.95, 0.08, f"$r = {r_b:.3f}$\ngradient = {slope_b:.2f}",
         transform=ax2.transAxes, fontsize=11, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

gs.tight_layout(fig, pad=1.5)
out_dir = args.output_dir
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "pub_main_equation_combined.png", dpi=300)
fig.savefig(out_dir / "pub_main_equation_combined.pdf")
plt.close(fig)
print(f"Saved to {out_dir}/")
print(f"Panel (a): slope={slope_a:.2f}, r={r_a:.3f}, "
      f"fit residual RMSE (log)={residual_rmse_a:.3f}, "
      f"prediction RMSE (log)={prediction_rmse_a:.3f}")
print(f"Panel (b): slope={slope_b:.2f}, r={r_b:.3f}")
