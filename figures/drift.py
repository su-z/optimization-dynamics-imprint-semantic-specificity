#!/usr/bin/env python3
"""Plot full-model D/V results from outputs/runs into outputs/."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "outputs" / "runs"
DEFAULT_OUTPUTS = (REPO_ROOT / "outputs" / "figures" / "pub_fig_nofreeze_dv.pdf",)
MODEL_SPECS = (
    {
        "model_key": "clip_b32",
        "title": "CLIP ViT-B/32",
        "subtitle": "full-model virtual step",
        "color": "#C44E52",
    },
    {
        "model_key": "minilm_l12",
        "title": "MiniLM-L12",
        "subtitle": "full-model virtual step",
        "color": "#4C72B0",
    },
)


def load_results(directory: Path, model: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    path = directory / f"drift_{model}.json"
    if not path.exists():
        previous_path = directory / f"dv_audit_{model}.json"
        if previous_path.is_file():
            path = previous_path
    result = json.loads(path.read_text())
    assert result["task"] in {"drift", "dv_audit"}
    assert result["model_key"] == model
    assert result["seed"] == 42 and result["virtual_estimation"]["n_batches"] == 64

    probes = result["probes"]
    summary = result["summary"]
    assert len(probes) == summary["n_probes"] == 96

    data = {
        "norm": np.asarray([row["observed_norm"] for row in probes], dtype=float),
        "D": np.asarray([row["D_tilde"] for row in probes], dtype=float),
        "V": np.asarray([row["V_tilde2"] for row in probes], dtype=float),
        "bin": np.asarray([row["norm_bin"] for row in probes], dtype=int),
    }
    assert all(np.isfinite(values).all() for values in data.values())
    assert (data["norm"] > 0).all()
    assert (data["V"] > 0).all()

    np.testing.assert_allclose(data["D"].mean(), summary["D_tilde"]["mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["V"].mean(), summary["V_tilde2"]["mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.corrcoef(data["D"], data["norm"])[0, 1],
        summary["corr_D_norm"]["estimate"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.corrcoef(data["V"], data["norm"])[0, 1],
        summary["corr_V2_norm"]["estimate"],
        rtol=0,
        atol=1e-12,
    )
    return summary, data


def bin_means(data: dict[str, np.ndarray], field: str) -> tuple[np.ndarray, np.ndarray]:
    bins = sorted(set(data["bin"].tolist()))
    x = np.asarray([data["norm"][data["bin"] == bin_id].mean() for bin_id in bins])
    y = np.asarray([data[field][data["bin"] == bin_id].mean() for bin_id in bins])
    return x, y


def format_number(value: float) -> str:
    if abs(value) < 0.1:
        return f"{value:.5f}"
    return f"{value:.3f}"


def annotation(summary: dict[str, Any], field: str) -> str:
    if field == "V":
        corr = summary["corr_V2_norm"]
        moments = summary["V_tilde2"]
        symbol = r"\tilde{V}^2"
    else:
        corr = summary["corr_D_norm"]
        moments = summary["D_tilde"]
        symbol = r"\tilde{D}"

    lo, hi = corr["ci95_probe_bootstrap"]
    text = (
        rf"$r({symbol},R)={corr['estimate']:.3f}$"
        "\n"
        rf"95% CI $[{lo:.3f},{hi:.3f}]$"
        "\n"
        rf"$\overline{{{symbol}}}={format_number(moments['mean'])}$"
    )
    if field == "D":
        text += f"\n$\\tilde{{D}}>0$: {summary['n_D_point_positive']}/{summary['n_probes']}"
    return text


def style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(True, color="#E2E2E2", linewidth=0.55, alpha=0.75)
    axis.tick_params(length=3, width=0.8)


def plot_panel(
    axis: plt.Axes,
    summary: dict[str, Any],
    data: dict[str, np.ndarray],
    field: str,
    color: str,
) -> None:
    order = np.argsort(data["norm"])
    axis.scatter(
        data["norm"][order],
        data[field][order],
        color=color,
        edgecolor="white",
        linewidth=0.25,
        alpha=0.68,
        s=24,
        zorder=2,
    )
    x_mean, y_mean = bin_means(data, field)
    axis.plot(x_mean, y_mean, color="#222222", linewidth=1.15, marker="o", markersize=3.1, zorder=3)

    if field == "V":
        axis.set_yscale("log")
        axis.set_ylabel(r"$\widetilde{\mathcal{V}}^{\,2}$")
    else:
        axis.axhline(0, color="#555555", linestyle="--", linewidth=0.75, zorder=1)
        axis.set_ylabel(r"$\widetilde{\mathcal{D}}$")
        axis.set_xlabel(r"embedding norm $R$")

    axis.text(
        0.04,
        0.96,
        annotation(summary, field),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "white",
            "edgecolor": "#BBBBBB",
            "alpha": 0.94,
        },
    )
    style_axis(axis)


def build_figure(results_dir: Path) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.55), sharex="col")

    for column, spec in enumerate(MODEL_SPECS):
        summary, data = load_results(results_dir, spec["model_key"])
        axes[0, column].set_title(f"{spec['title']}\n{spec['subtitle']}", fontweight="bold")
        plot_panel(axes[0, column], summary, data, "V", spec["color"])
        plot_panel(axes[1, column], summary, data, "D", spec["color"])

    for axis, label in zip(axes.flat, "ABCD", strict=True):
        axis.text(-0.17, 1.05, label, transform=axis.transAxes, fontsize=12.5, fontweight="bold")

    figure.suptitle("Drift and update variance across embedding norms", fontsize=12.5, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", "--artifact-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--output",
        action="append",
        type=Path,
        help="PDF destination; repeat for multiple byte-identical copies",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = tuple(args.output) if args.output else DEFAULT_OUTPUTS
    figure = build_figure(args.results_dir)
    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format="pdf",
        bbox_inches="tight",
        metadata={"Creator": "figures/drift.py", "CreationDate": None, "ModDate": None},
    )
    plt.close(figure)

    payload = buffer.getvalue()
    assert payload.startswith(b"%PDF")
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
        print(f"Saved {output} ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
