"""Write unrounded paper statistics from completed measurements to CSV."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from reproduce import COLLECTIONS


def read(path):
    return json.loads(path.read_text())


def rows(name, root):
    if name == "temporal":
        for model in ("openclip_l14", "clip_b32"):
            run = read(root / name / f"{model}.json")
            probes = run["summary"]["probes"]
            states = run["states"]
            if run["status"] != "completed" or len(states) != 40 or len(probes) != 32:
                raise ValueError(f"Expected 40 states and 32 probes for {model}")
            for depth in range(2, 6):
                values = [
                    mean(s["D_over_eta"][i] for s in states)
                    for i, p in enumerate(probes)
                    if p["wordnet_depth"] == depth
                ]
                yield dict(model=model, depth=depth, probes=len(values), mean_drift=mean(values))
    elif name == "heldout":
        for model, datasets in COLLECTIONS.items():
            key = "clip_b32" if model == "clip" else "minilm_l12"
            for dataset in datasets:
                run = read(root / name / f"{dataset}_{key}" / "results.json")
                split = run["splits"][0]
                if split["seed"] != 20260724:
                    raise ValueError("Expected seed 20260724 for the first split")
                score = split["native_norm"]
                effect = score["paired_vs_cosine"]
                lo, hi = effect["ci95"]
                yield dict(
                    model=key,
                    dataset=dataset,
                    alpha=score["selected_alpha"],
                    delta=effect["mean_difference"],
                    ci_low=lo,
                    ci_high=hi,
                    shown_in_table_3=lo > 0,
                )
    elif name == "qa":
        from experiments.qa import MODELS, PAPER_PAIR_COUNT

        reference_ids = None
        for model in MODELS:
            directory = root / name / model
            summary = read(directory / "summary.json")
            if summary["model"] != model or summary["n"] != PAPER_PAIR_COUNT:
                raise ValueError(f"Expected paper Q/A data for {model}")
            with (directory / "pairs.csv").open() as stream:
                pairs = list(csv.DictReader(stream))
            ids = {p["id"] for p in pairs}
            if len(pairs) != PAPER_PAIR_COUNT or len(ids) != PAPER_PAIR_COUNT:
                raise ValueError(f"Expected 2,000 distinct pairs for {model}")
            if reference_ids is not None and ids != reference_ids:
                raise ValueError(f"Q/A pair IDs differ across models for {model}")
            reference_ids = ids
            diffs = [float(p["specific_norm"]) - float(p["general_norm"]) for p in pairs]
            yield dict(
                model=model,
                n=len(diffs),
                paired_t=len(diffs) ** 0.5 * mean(diffs) / stdev(diffs),
                pct_norm_lower=100 * mean(d < 0 for d in diffs),
                pct_cosine_lower=100
                * mean(float(p["specific_cosine"]) < float(p["general_cosine"]) for p in pairs),
            )
    else:
        from scipy.stats import pearsonr

        folders = sorted((root / name).glob("*/probe_results.csv"))
        if len(folders) != 14:
            raise ValueError("Expected records for all 14 CIFAR-10H models")
        for path in folders:
            model = read(path.with_name("summary.json"))
            with path.open() as stream:
                probes = list(csv.DictReader(stream))
            if len(probes) != 256 or len({p["probe_idx"] for p in probes}) != 256:
                raise ValueError(f"Expected 256 distinct probes for {model['name']}")
            heating = [float(p["V_tilde2"]) for p in probes]
            row = {"model": model["model_id"]}
            for column in ("model_entropy", "human_entropy", "pretrain_norm"):
                stat = pearsonr(heating, [float(p[column]) for p in probes])
                row[f"r_{column}"], row[f"p_{column}"] = stat
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["temporal", "heldout", "qa", "cifar"])
    parser.add_argument("--results", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    values = list(rows(args.experiment, args.results))
    path = args.results / "tables" / f"{args.experiment}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    print(path)
