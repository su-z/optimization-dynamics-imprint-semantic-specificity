#!/usr/bin/env python3
"""Measure drift on fixed WordNet probes across MultiNLI training states."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import measurement as core
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from temporal_probes import select_probes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openclip_l14", choices=["openclip_l14", "clip_b32"])
    parser.add_argument(
        "--probe-file", "--probe-artifact", type=Path,
        help="Reuse concept names from an existing selection and recompute their properties",
    )
    parser.add_argument("--probe-batch-size", type=int, default=64)
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute training activations during backward to reduce memory",
    )
    parser.add_argument(
        "--empty-mps-cache",
        action="store_true",
        help="Release unused Apple GPU allocations after every real/virtual update",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--training-pool-size", type=int, default=20_000)
    parser.add_argument("--training-pairs", type=Path)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--train-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--burn-in-steps", type=int, default=1_000)
    parser.add_argument("--measurement-states", type=int, default=40)
    parser.add_argument("--measure-every", type=int, default=100)
    parser.add_argument("--virtual-batches", type=int, default=64)
    parser.add_argument("--virtual-batch-size", type=int, default=32)
    parser.add_argument("--virtual-lr", type=float)
    parser.add_argument(
        "--common-virtual-batches",
        action="store_true",
        help="reuse the same virtual-minibatch sequence at every optimizer state",
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=4_000)
    return parser.parse_args()


def load_training_pairs(
    path: Path | None,
    pool_size: int,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    if path is None:
        return core.load_mnli_entailment_pairs(pool_size)
    pairs: list[tuple[str, str]] = []
    with path.open("rb") as handle:
        for raw_line in handle:
            row = json.loads(raw_line)
            pairs.append((str(row["premise"]), str(row["hypothesis"])))
    if len(pairs) != pool_size:
        raise ValueError(f"Training-pair file has {len(pairs)} rows, expected {pool_size}")
    return pairs, {
        "repository": "nyu-mll/multi_nli",
        "split": "train",
        "pair_type": "entailment",
        "pair_pool_size": len(pairs),
        "staged_jsonl": path.name,
    }


def contrastive_loss(
    encoder: core.Encoder,
    pairs: Sequence[tuple[str, str]],
    temperature: float,
) -> torch.Tensor:
    anchor = encoder.forward_texts([pair[0] for pair in pairs], role="query")
    positive = encoder.forward_texts([pair[1] for pair in pairs], role="doc")
    logits = F.normalize(anchor, dim=-1) @ F.normalize(positive, dim=-1).T
    labels = torch.arange(len(pairs), device=encoder.device)
    return F.cross_entropy(logits / temperature, labels)


def lag1(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 3 or np.std(arr[:-1]) == 0 or np.std(arr[1:]) == 0:
        return float("nan")
    return float(np.corrcoef(arr[:-1], arr[1:])[0, 1])


def circular_block_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Return a 95% moving-block-bootstrap CI for each column mean."""
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    n_states = matrix.shape[0]
    block = max(2, int(math.ceil(math.sqrt(n_states))))
    n_blocks = int(math.ceil(n_states / block))
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, matrix.shape[1]), dtype=float)
    offsets = np.arange(block)
    for index in range(n_boot):
        starts = rng.integers(0, n_states, size=n_blocks)
        selected = ((starts[:, None] + offsets[None, :]) % n_states).ravel()
        boot[index] = matrix[selected[:n_states]].mean(axis=0)
    return np.quantile(boot, [0.025, 0.975], axis=0).T


def corr(a: np.ndarray, b: np.ndarray, kind: str) -> float:
    if kind == "pearson":
        return float(stats.pearsonr(a, b).statistic)
    return float(stats.spearmanr(a, b).statistic)


def summarize(
    probes: list[dict[str, Any]],
    states: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    norms = np.asarray([state["norm"] for state in states], dtype=float)
    drift = np.asarray([state["D_over_eta"] for state in states], dtype=float)
    n_states, n_probes = drift.shape
    temporal_d_ci = circular_block_mean_ci(drift, n_boot=n_boot, seed=seed + 1)
    temporal_norm_ci = circular_block_mean_ci(norms, n_boot=n_boot, seed=seed + 2)
    index = np.arange(n_states, dtype=float)

    probe_rows = []
    for probe_index, probe in enumerate(probes):
        d = drift[:, probe_index]
        r = norms[:, probe_index]
        norm_trend = stats.linregress(index, r)
        probe_rows.append(
            {
                **probe,
                "D_over_eta_time_mean": float(d.mean()),
                "D_over_eta_time_std": float(d.std(ddof=1)),
                "D_over_eta_block_bootstrap_ci95": temporal_d_ci[probe_index].tolist(),
                "D_sign_changes": int(np.sum(np.signbit(d[1:]) != np.signbit(d[:-1]))),
                "D_has_both_signs": bool(d.min() < 0 < d.max()),
                "D_lag1": lag1(d),
                "norm_time_mean": float(r.mean()),
                "norm_time_std": float(r.std(ddof=1)),
                "norm_temporal_cv": float(r.std(ddof=1) / max(r.mean(), 1e-30)),
                "norm_block_bootstrap_ci95": temporal_norm_ci[probe_index].tolist(),
                "norm_linear_slope_per_measurement": float(norm_trend.slope),
                "norm_linear_slope_p_two_sided": float(norm_trend.pvalue),
                "norm_lag1": lag1(r),
            }
        )

    rank_correlations = []
    for left in range(n_states):
        for right in range(left + 1, n_states):
            rank_correlations.append(float(stats.spearmanr(drift[left], drift[right]).statistic))

    properties = {
        "prespecified_hub_score": np.asarray(
            [row["prespecified_hub_score"] for row in probes], dtype=float
        ),
        "semantic_k10_occurrence": np.asarray(
            [row["semantic_k10_occurrence"] for row in probes], dtype=float
        ),
        "wordnet_depth": np.asarray([row["wordnet_depth"] for row in probes], dtype=float),
        "log1p_semcor_count": np.log1p(
            np.asarray([row["semcor_count"] for row in probes], dtype=float)
        ),
        "state_matched_norm": norms,
    }
    associations: dict[str, Any] = {}
    for name, values in properties.items():
        pearson_by_state = np.asarray(
            [
                corr(values[state] if values.ndim == 2 else values, drift[state], "pearson")
                for state in range(n_states)
            ]
        )
        spearman_by_state = np.asarray(
            [
                corr(values[state] if values.ndim == 2 else values, drift[state], "spearman")
                for state in range(n_states)
            ]
        )
        associations[name] = {
            "pearson_at_time_averaged_drift": corr(
                values.mean(axis=0) if values.ndim == 2 else values,
                drift.mean(axis=0),
                "pearson",
            ),
            "spearman_at_time_averaged_drift": corr(
                values.mean(axis=0) if values.ndim == 2 else values,
                drift.mean(axis=0),
                "spearman",
            ),
            "pearson_by_state_range": [
                float(pearson_by_state.min()),
                float(pearson_by_state.max()),
            ],
            "pearson_by_state_median": float(np.median(pearson_by_state)),
            "pearson_state_block_bootstrap_mean_ci95": (
                circular_block_mean_ci(pearson_by_state, n_boot=n_boot, seed=seed + 11)[0].tolist()
            ),
            "spearman_by_state_range": [
                float(spearman_by_state.min()),
                float(spearman_by_state.max()),
            ],
            "spearman_by_state_median": float(np.median(spearman_by_state)),
            "spearman_state_block_bootstrap_mean_ci95": (
                circular_block_mean_ci(spearman_by_state, n_boot=n_boot, seed=seed + 12)[0].tolist()
            ),
        }

    mean_norm = norms.mean(axis=1)
    mean_norm_trend = stats.linregress(index, mean_norm)
    return {
        "n_states": n_states,
        "n_probes": n_probes,
        "n_probes_with_both_drift_signs": int(sum(row["D_has_both_signs"] for row in probe_rows)),
        "drift_rank_spearman_across_state_pairs": {
            "minimum": float(np.min(rank_correlations)),
            "median": float(np.median(rank_correlations)),
            "maximum": float(np.max(rank_correlations)),
        },
        "selected_set_mean_norm": mean_norm.tolist(),
        "selected_set_mean_norm_linear_slope_per_measurement": float(mean_norm_trend.slope),
        "selected_set_mean_norm_linear_slope_p_two_sided": float(mean_norm_trend.pvalue),
        "selected_set_mean_norm_lag1": lag1(mean_norm),
        "drift_property_associations": associations,
        "probes": probe_rows,
        "interpretation_boundary": (
            "The optimizer state, not the virtual minibatch, is the temporal "
            f"sampling unit. The {n_probes} probes are deterministic drift-blind selections, "
            "not a probability sample. A nonstationary norm trend invalidates a "
            "stationary semantic interpretation even when conditional minibatch "
            "intervals are narrow."
        ),
    }


def main() -> None:
    args = parse_args()
    if args.measurement_states < 3 or args.virtual_batches < 2 or args.probe_batch_size < 1:
        raise ValueError("need at least 3 states and 2 virtual batches")
    core.set_seed(args.seed)
    training_pairs, mnli_provenance = load_training_pairs(
        args.training_pairs,
        args.training_pool_size,
    )
    encoder = core.Encoder.load(args.model)
    concepts = None
    if args.probe_file:
        selection = json.loads(args.probe_file.read_text())
        if selection.get("task") not in {"outward_mnli", "temporal_probe_selection"}:
            raise ValueError("Expected a temporal probe selection file")
        if selection["model_key"] != args.model:
            raise ValueError("Probe file is for a different model")
        concepts = [row["concept"] for row in selection["baseline_probes"]]
    probes = select_probes(encoder, args.data_root, args.seed, concepts)
    concepts = [row["concept"] for row in probes]
    if args.gradient_checkpointing:
        encoder.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    spec = core.MODEL_SPECS[args.model]
    temperature = float(spec["temperature"])
    train_lr = float(args.train_lr or spec["dv_lr"])
    virtual_lr = float(args.virtual_lr or spec["dv_lr"])
    optimizer = torch.optim.SGD(
        encoder.model.parameters(),
        lr=train_lr,
        weight_decay=args.weight_decay,
    )
    train_rng = random.Random(args.seed + 50_001)
    states: list[dict[str, Any]] = []
    train_losses: list[float] = []
    started = time.perf_counter()
    last_measurement_step = args.burn_in_steps + (args.measurement_states - 1) * args.measure_every

    def probe_fn() -> torch.Tensor:
        return torch.cat(
            [
                encoder.forward_texts(concepts[start : start + args.probe_batch_size], role="plain")
                for start in range(0, len(concepts), args.probe_batch_size)
            ],
            dim=0,
        )

    for step in range(1, last_measurement_step + 1):
        sampled = train_rng.sample(training_pairs, args.train_batch_size)
        encoder.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = contrastive_loss(encoder, sampled, temperature)
        loss.backward()
        optimizer.step()
        train_losses.append(float(loss.detach().cpu()))
        if args.empty_mps_cache and encoder.device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        should_measure = (
            step >= args.burn_in_steps and (step - args.burn_in_steps) % args.measure_every == 0
        )
        if not should_measure:
            if step % 100 == 0:
                core.log(
                    "temporal training progress",
                    step=step,
                    total=last_measurement_step,
                    recent_loss=float(np.mean(train_losses[-100:])),
                )
            continue

        state_index = len(states)
        virtual_seed = (
            args.seed + 100_000
            if args.common_virtual_batches
            else args.seed + 100_000 + state_index
        )
        estimate = core.estimate_virtual_dv(
            encoder,
            probe_fn,
            training_pairs,
            n_batches=args.virtual_batches,
            batch_size=args.virtual_batch_size,
            learning_rate=virtual_lr,
            temperature=temperature,
            seed=virtual_seed,
            progress_every=max(8, args.virtual_batches // 4),
            empty_mps_cache=args.empty_mps_cache,
        )
        d_over_eta = np.asarray(estimate["D_tilde"], dtype=float) / virtual_lr
        ci_low = np.asarray(estimate["D_ci_low"], dtype=float) / virtual_lr
        ci_high = np.asarray(estimate["D_ci_high"], dtype=float) / virtual_lr
        states.append(
            {
                "state_index": state_index,
                "optimizer_step": step,
                "virtual_minibatch_seed": virtual_seed,
                "norm": np.asarray(estimate["base_norm"], dtype=float).tolist(),
                "D_over_eta": d_over_eta.tolist(),
                "D_over_eta_conditional_ci95": np.column_stack([ci_low, ci_high]).tolist(),
                "mean_virtual_loss": float(np.mean(estimate["losses"])),
                "recent_training_loss": float(np.mean(train_losses[-100:])),
                "restoration_max_relative_probe_error": float(
                    estimate["restoration_max_relative_probe_error"]
                ),
            }
        )
        partial = {
            "schema_version": 1,
            "task": "temporal_drift",
            "status": "running",
            "model_key": args.model,
            "model_id": encoder.model_id,
            "model_revision": encoder.model_revision,
            "seed": args.seed,
            "probe_file": args.probe_file.name if args.probe_file else None,
            "baseline_probes": probes,
            "gradient_dataset": mnli_provenance,
            "configuration": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
            "states": states,
            "elapsed_seconds": time.perf_counter() - started,
        }
        core.write_json(args.output, partial)
        core.log(
            "temporal measurement complete",
            state=state_index + 1,
            total=args.measurement_states,
            optimizer_step=step,
        )

    result = {
        "schema_version": 1,
        "task": "temporal_drift",
        "status": "completed",
        "model_key": args.model,
        "model_id": encoder.model_id,
        "model_revision": encoder.model_revision,
        "seed": args.seed,
        "probe_file": args.probe_file.name if args.probe_file else None,
        "baseline_probes": probes,
        "gradient_dataset": mnli_provenance,
        "configuration": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        "states": states,
        "summary": summarize(
            probes,
            states,
            n_boot=args.bootstrap_replicates,
            seed=args.seed,
        ),
        "runtime": core.runtime_metadata(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    core.write_json(args.output, result)


if __name__ == "__main__":
    main()
