"""Render BEIR and judged-pool CAR curves from the experiment sweeps."""

import argparse
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(values):
    import numpy as np

    a = np.asarray(values, dtype=float)
    require(a.size > 0 and np.isfinite(a).all(), "Empty or non-finite measurements")
    return a


def sweep(path, model=None, dataset=None):
    d = read_json(path)
    if model:
        require(d["model"] == model, f"Wrong sweep model: {path}")
    if dataset:
        require(d["dataset"] == dataset, f"Wrong sweep dataset: {path}")
    s = d["alpha_sweep"]
    keys = sorted(s, key=float)
    require(
        len(keys) > 1 and len({float(k) for k in keys}) == len(keys),
        "Invalid alpha grid",
    )
    numeric([float(k) for k in keys])
    zeros = [k for k in keys if float(k) == 0]
    require(len(zeros) == 1, "Sweep must contain an exact alpha=0 cosine baseline")
    return d, s, keys, zeros[0]


def ndcg(value):
    x = float(value["NDCG@10"])
    require(math.isfinite(x) and 0 <= x <= 1, "Invalid NDCG@10")
    return x


def car_scope(data):
    if data.get("sweep_partition") == "all":
        return "all-query sweep"
    return "development sweep" if "n_queries_tune" in data else "sweep"


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    return plt


def save(fig, dest):
    fig.savefig(dest, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    pyplot().close(fig)
    return [dest]


def beir_figure(asset, paths, out):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, model in zip(axes, ("clip", "minilm-l12")):
        for item in asset["series"]:
            if item["model"] != model:
                continue
            _, s, keys, zero = sweep(paths[item["key"]], model, item["dataset"])
            baseline = ndcg(s[zero])
            require(baseline > 0, "Zero cosine baseline")
            x, y = numeric([float(k) for k in keys]), numeric([ndcg(s[k]) / baseline for k in keys])
            axis.plot(x, y, "o-", markersize=3, label=item["dataset"])
        axis.axhline(1, color="gray", ls="--", lw=0.8)
        axis.set(
            xlabel=r"$\alpha$",
            ylabel="NDCG@10 / cosine",
            title="CLIP ViT-B/32" if model == "clip" else "MiniLM-L12",
        )
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    return save(fig, out / asset["output"])


def car_figure(asset, paths, out):
    import numpy as np

    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, model in zip(axes, ("clip", "minilm-l12")):
        d, s, keys, _ = sweep(paths[model], model)
        require(d.get("pool_only") is True, "CAR plot requires a judged-pool run")
        x = numeric([float(k) for k in keys])
        for depth, color in zip(("2", "3", "4"), ("#E91E63", "#9C27B0", "#3F51B5")):
            y = numeric([ndcg(s[k]["by_depth"][depth]) for k in keys])
            axis.plot(x, y, "o-", color=color, markersize=3, label="depth " + depth)
            available = [s[k].get("per_query_ndcg_by_depth", {}).get(depth) for k in keys]
            if any(available):
                require(
                    all(available),
                    "Incomplete per-query CAR intervals across alpha grid",
                )
                query_ids = set(available[0])
                require(
                    all(set(v) == query_ids for v in available),
                    "CAR query IDs change across alpha",
                )
                ci = []
                for vals, mean in zip(available, y):
                    a = numeric([vals[q] for q in sorted(query_ids)])
                    require(
                        np.isclose(a.mean(), mean, atol=1e-5),
                        "CAR per-query means disagree with sweep",
                    )
                    rng = np.random.default_rng(42)
                    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
                    ci.append(np.percentile(means, [2.5, 97.5]))
                lo, hi = np.array(ci).T
                axis.fill_between(x, lo, hi, color=color, alpha=0.12)
        axis.axvline(0, color="gray", ls="--", lw=0.8)
        scope = car_scope(d)
        axis.set(title=f"{model}: judged-pool {scope}", xlabel=r"$\alpha$", ylabel="NDCG@10")
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    return save(fig, out / asset["output"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["beir", "car"])
    parser.add_argument("--results", type=Path, default=Path("outputs"))
    parser.add_argument("--run-stamp", help="Timestamp of the sweep files to plot")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    root = args.results / args.experiment
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def sweep_path(key):
        if args.run_stamp:
            return root / f"{key}_alpha_sweep_{args.run_stamp}.json"
        pattern = f"{key}_alpha_sweep_*.json"
        files = sorted(root.glob(pattern))
        if len(files) != 1:
            raise ValueError(
                f"Expected one file for {root / pattern}, found {len(files)}. "
                "Select a run with --run-stamp."
            )
        return files[0]

    if args.experiment == "car":
        paths = {m: sweep_path(f"car_{m}") for m in ("clip", "minilm-l12")}
        car_figure({"output": "car.pdf"}, paths, args.output_dir)
    else:
        series, paths = [], {}
        for model, datasets in [
            ("clip", ("scifact", "arguana", "scidocs")),
            ("minilm-l12", ("scifact", "fiqa", "arguana")),
        ]:
            for dataset in datasets:
                key = f"{dataset}_{model}"
                paths[key] = sweep_path(key)
                series.append(dict(key=key, dataset=dataset, model=model))
        beir_figure({"series": series, "output": "beir.pdf"}, paths, args.output_dir)


if __name__ == "__main__":
    main()
