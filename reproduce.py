"""Print or run the experiment commands used for a paper result."""

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLLECTIONS = {
    "clip": ("scifact", "arguana", "scidocs"),
    "minilm-l12": ("scifact", "fiqa", "arguana"),
}


def commands(name, qa_data):
    if name in ("beir", "car"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run_stamp = ["--run-stamp", stamp]
    if name == "balance":
        yield ["experiments/balance.py", "--max-train-updates", "28000"]
        yield ["figures/balance.py"]
    elif name == "drift":
        for model in ("clip_b32", "minilm_l12"):
            yield [
                "experiments/drift.py",
                "--model",
                model,
                "--output",
                f"outputs/runs/drift_{model}.json",
            ]
        yield ["figures/drift.py"]
    elif name == "temporal":
        for model in ("openclip_l14", "clip_b32"):
            yield [
                "experiments/temporal.py",
                "--model",
                model,
                "--burn-in-steps",
                "5000",
                "--measurement-states",
                "40",
                "--measure-every",
                "100",
                "--virtual-batches",
                "256",
                "--common-virtual-batches",
                "--output",
                f"outputs/temporal/{model}.json",
            ]
    elif name == "qa":
        models = json.loads((ROOT / "experiments/qa_models.json").read_text())
        for model in models:
            yield ["experiments/qa.py", "--model", model, "--data", qa_data, "--paper-input"]
    elif name == "cifar":
        yield ["experiments/cifar.py", "--device", "cuda:0"]
    elif name == "car":
        for model in COLLECTIONS:
            yield [
                "experiments/car.py", "--model", model, "--alpha-sweep",
                "--sweep-split", "all", *run_stamp,
            ]
        yield ["figures/retrieval.py", "car", *run_stamp]
    else:
        for model, datasets in COLLECTIONS.items():
            for dataset in datasets:
                if name == "beir":
                    yield [
                        "experiments/beir_sweep.py",
                        "--model",
                        model,
                        "--dataset",
                        dataset,
                        "--alpha-sweep",
                        *run_stamp,
                    ]
                else:
                    key = "clip_b32" if model == "clip" else "minilm_l12"
                    yield ["experiments/heldout.py", "--model", key, "--dataset", dataset]
        if name == "beir":
            yield ["figures/retrieval.py", "beir", *run_stamp]
    if name in ("cifar", "qa", "heldout", "temporal"):
        yield ["tables.py", name]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=["balance", "beir", "drift", "car", "temporal", "qa", "heldout", "cifar"],
    )
    parser.add_argument(
        "--qa-data", type=Path, help="Matched Q/A JSONL, relative to the caller's working directory"
    )
    parser.add_argument("--run", action="store_true", help="Execute the printed commands")
    args = parser.parse_args()
    qa_data = str(args.qa_data.resolve()) if args.qa_data else "data/qa.jsonl"
    for command in commands(args.experiment, qa_data):
        print(shlex.join(["uv", "run", *command]), flush=True)
        if args.run:
            subprocess.run([sys.executable, *command], cwd=ROOT, check=True)
