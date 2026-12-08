"""Measure drift and update variance on norm-stratified vocabulary probes."""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from measurement import (
    MODEL_SPECS,
    SEED,
    Encoder,
    estimate_virtual_dv,
    load_mnli_entailment_pairs,
    set_seed,
    write_json,
)
from scipy import stats

PAPER_DV_SEED = 42

PAPER_DV_BATCHES = 64

PAPER_DV_TEXT_MAX_LENGTH = 128


def percentile_ci(values: np.ndarray, level: float = 0.95) -> list[float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [float("nan"), float("nan")]
    tail = (1.0 - level) / 2.0
    return [
        float(np.quantile(values, tail)),
        float(np.quantile(values, 1.0 - tail)),
    ]


def mean_t_ci(values: Sequence[float], level: float = 0.95) -> list[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return [float("nan"), float("nan")]
    mean = float(arr.mean())
    sem = float(stats.sem(arr))
    delta = float(stats.t.ppf((1 + level) / 2, len(arr) - 1) * sem)
    return [mean - delta, mean + delta]


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def residualize(y: Sequence[float], controls: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y, dtype=float)
    c = np.asarray(controls, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    design = np.column_stack([np.ones(len(y_arr)), c])
    coef, *_ = np.linalg.lstsq(design, y_arr, rcond=None)
    return y_arr - design @ coef


def partial_corr(
    x: Sequence[float], y: Sequence[float], controls: Sequence[float] | np.ndarray
) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    c_arr = np.asarray(controls, dtype=float)
    if c_arr.ndim == 1:
        c_arr = c_arr[:, None]
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(c_arr).all(axis=1)
    if mask.sum() < c_arr.shape[1] + 3:
        return float("nan")
    return pearson(residualize(x_arr[mask], c_arr[mask]), residualize(y_arr[mask], c_arr[mask]))


def bootstrap_corr_ci(
    x: Sequence[float],
    y: Sequence[float],
    controls: Sequence[float] | np.ndarray | None = None,
    n_boot: int = 4000,
    seed: int = SEED,
) -> dict[str, Any]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    c_arr = None if controls is None else np.asarray(controls, dtype=float)
    if c_arr is not None and c_arr.ndim == 1:
        c_arr = c_arr[:, None]
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if c_arr is not None:
        mask &= np.isfinite(c_arr).all(axis=1)
    x_arr, y_arr = x_arr[mask], y_arr[mask]
    if c_arr is not None:
        c_arr = c_arr[mask]
    point = pearson(x_arr, y_arr) if c_arr is None else partial_corr(x_arr, y_arr, c_arr)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x_arr), size=len(x_arr))
        value = (
            pearson(x_arr[idx], y_arr[idx])
            if c_arr is None
            else partial_corr(x_arr[idx], y_arr[idx], c_arr[idx])
        )
        if math.isfinite(value):
            boots.append(value)
    return {
        "estimate": point,
        "ci95_probe_bootstrap": percentile_ci(np.asarray(boots)),
        "n": int(len(x_arr)),
        "n_boot": n_boot,
    }


def sample_summary(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "ci95_mean_t": mean_t_ci(arr),
    }


def valid_vocab_token(token: str) -> bool:
    if not token or token.startswith("[") or token.startswith("<"):
        return False
    stripped = (
        token.replace("##", "")
        .replace(" ", "")
        .replace("Ġ", "")
        .replace("</w>", "")
        .replace("Ċ", "")
    )
    return len(stripped) >= 2 and any(char.isalpha() for char in stripped)


def norm_stratified_indices(
    norms: np.ndarray, n_bins: int, per_bin: int, seed: int
) -> tuple[list[int], list[int]]:
    order = np.argsort(norms, kind="stable")
    bins = np.array_split(order, n_bins)
    rng = random.Random(seed)
    selected: list[int] = []
    labels: list[int] = []
    for bin_index, bin_values in enumerate(bins):
        candidates = [int(i) for i in bin_values]
        rng.shuffle(candidates)
        if len(candidates) < per_bin:
            raise RuntimeError("not enough candidates for stratified sampling")
        chosen = candidates[:per_bin]
        selected.extend(chosen)
        labels.extend([bin_index] * per_bin)
    paired = sorted(zip(selected, labels), key=lambda item: (item[1], float(norms[item[0]])))
    return [x[0] for x in paired], [x[1] for x in paired]


def scan_vocab_probes(
    encoder: Encoder,
    n_bins: int = 8,
    per_bin: int = 12,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], Callable[[], torch.Tensor]]:
    vocab = encoder.tokenizer.get_vocab()
    if encoder.kind == "mean":
        candidates = sorted(
            [
                (token, int(token_id))
                for token, token_id in vocab.items()
                if valid_vocab_token(token)
            ],
            key=lambda item: item[1],
        )
        all_norms: list[float] = []
        was_training = encoder.model.training
        encoder.model.eval()
        with torch.no_grad():
            for start in range(0, len(candidates), 512):
                ids = [item[1] for item in candidates[start : start + 512]]
                all_norms.extend(encoder.encode_token_ids(ids).norm(dim=1).detach().cpu().tolist())
        if was_training:
            encoder.model.train()
        selected, bin_labels = norm_stratified_indices(np.asarray(all_norms), n_bins, per_bin, seed)
        selected_items = [candidates[i] for i in selected]
        rows = [
            {
                "token": token,
                "token_id": token_id,
                "observed_norm": float(all_norms[index]),
                "norm_bin": int(bin_label),
            }
            for index, (token, token_id), bin_label in zip(selected, selected_items, bin_labels)
        ]

        def probe_fn() -> torch.Tensor:
            return encoder.encode_token_ids([row["token_id"] for row in rows])

        return rows, probe_fn

    # Tokenizer vocabulary order breaks ties in the stable norm sort.
    candidates = [token for token in vocab if valid_vocab_token(token)]
    embeddings = encoder.encode(candidates, role="plain", batch_size=256, max_length=77)
    all_norms = np.linalg.norm(embeddings, axis=1)
    selected, bin_labels = norm_stratified_indices(all_norms, n_bins, per_bin, seed)
    rows = [
        {
            "token": candidates[index],
            "token_id": int(vocab[candidates[index]]),
            "observed_norm": float(all_norms[index]),
            "norm_bin": int(bin_label),
        }
        for index, bin_label in zip(selected, bin_labels)
    ]

    def probe_fn() -> torch.Tensor:
        return encoder.forward_texts([row["token"] for row in rows], role="plain")

    return rows, probe_fn


def summarize_dv_rows(rows: Sequence[dict[str, Any]], n_boot: int = 4000) -> dict[str, Any]:
    norm = np.asarray([row["observed_norm"] for row in rows], dtype=float)
    d_value = np.asarray([row["D_tilde"] for row in rows], dtype=float)
    v_value = np.asarray([row["V_tilde2"] for row in rows], dtype=float)
    d_low = np.asarray([row["D_ci95_mc"][0] for row in rows], dtype=float)
    d_high = np.asarray([row["D_ci95_mc"][1] for row in rows], dtype=float)
    return {
        "n_probes": len(rows),
        "norm": sample_summary(norm),
        "D_tilde": sample_summary(d_value),
        "V_tilde2": sample_summary(v_value),
        "n_D_point_positive": int((d_value > 0).sum()),
        "n_D_ci_entirely_positive": int((d_low > 0).sum()),
        "n_D_ci_entirely_negative": int((d_high < 0).sum()),
        "corr_V2_norm": bootstrap_corr_ci(norm, v_value, n_boot=n_boot, seed=SEED + 1),
        "corr_D_norm": bootstrap_corr_ci(norm, d_value, n_boot=n_boot, seed=SEED + 2),
        "corr_D_V2": bootstrap_corr_ci(d_value, v_value, n_boot=n_boot, seed=SEED + 3),
    }


def dv_rows_from_estimate(
    metadata: Sequence[dict[str, Any]], estimate: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for i, source in enumerate(metadata):
        row = dict(source)
        row.update(
            {
                "observed_norm": float(estimate["base_norm"][i]),
                "D_tilde": float(estimate["D_tilde"][i]),
                "D_ci95_mc": [
                    float(estimate["D_ci_low"][i]),
                    float(estimate["D_ci_high"][i]),
                ],
                "V_tilde2": float(estimate["V_tilde2"][i]),
                "V_ci95_mc_approx": [
                    float(estimate["V_ci_low_approx"][i]),
                    float(estimate["V_ci_high_approx"][i]),
                ],
            }
        )
        rows.append(row)
    return rows


def measure_drift(args: argparse.Namespace) -> dict[str, Any]:
    if args.model not in {"clip_b32", "minilm_l12"}:
        raise ValueError("Drift measurement requires clip_b32 or minilm_l12")
    set_seed(args.seed)
    encoder = Encoder.load(args.model)
    if args.model == "minilm_l12":
        hidden = int(encoder.model.config.hidden_size)
        output_head = torch.nn.Linear(
            hidden, hidden, bias=False, device=encoder.device, dtype=torch.float32
        )
        with torch.no_grad():
            output_head.weight.copy_(
                torch.eye(hidden, device=encoder.device, dtype=output_head.weight.dtype)
            )
        encoder.model.probe_output_head = output_head
        encoder.max_length = PAPER_DV_TEXT_MAX_LENGTH
    pairs, mnli_provenance = load_mnli_entailment_pairs(20000)
    probes, probe_fn = scan_vocab_probes(encoder, seed=args.seed)
    spec = MODEL_SPECS[args.model]
    estimate = estimate_virtual_dv(
        encoder,
        probe_fn,
        pairs,
        n_batches=args.batches,
        batch_size=64,
        learning_rate=float(spec["dv_lr"]),
        temperature=float(spec["temperature"]),
        seed=args.seed + 17,
        progress_every=max(8, args.batches // 16),
    )
    n_bins = len({row["norm_bin"] for row in probes})
    rows = dv_rows_from_estimate(probes, estimate)
    summary = summarize_dv_rows(rows)
    aggregate_d_batch = np.asarray(estimate["D_batch"], dtype=float).mean(axis=1)
    aggregate_v_batch = np.asarray(estimate["V_centered_energy_batch"], dtype=float).mean(axis=1)
    summary["shared_batch_mc_uncertainty"] = {
        "mean_D_tilde": float(aggregate_d_batch.mean()),
        "mean_D_tilde_ci95_batch_t": mean_t_ci(aggregate_d_batch),
        "mean_V_tilde2": float(aggregate_v_batch.mean()),
        "mean_V_tilde2_ci95_batch_t_approx": mean_t_ci(aggregate_v_batch),
        "unit": (
            f"one value per shared virtual minibatch, averaged across all {len(probes)} probes; "
            "V uses energy centered on the full-sample mean update"
        ),
    }
    return {
        "schema_version": 1,
        "task": "drift",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "model_key": args.model,
        "model_id": encoder.model_id,
        "model_revision": encoder.model_revision,
        "scope": (
            "all pretrained text parameters plus the initialized identity projection head"
            if args.model == "minilm_l12"
            else (
                "all CLIP text-tower and text-projection parameters; the omitted vision "
                "tower receives no gradient from the text-only objective"
            )
        ),
        "text_max_length": encoder.max_length,
        "dataset": {
            "name": "nyu-mll/multi_nli",
            "split": "train",
            "pair_type": "entailment",
            "pair_pool_size": len(pairs),
            **mnli_provenance,
        },
        "probe_sampling": {
            "n_probes": len(probes),
            "n_norm_bins": n_bins,
            "probes_per_bin": len(probes) // n_bins,
            "vocabulary_filter": ">=2 alphabetic characters after tokenizer marker removal",
        },
        "virtual_estimation": {
            "n_batches": args.batches,
            "batch_size": 64,
            "learning_rate": float(spec["dv_lr"]),
            "temperature": float(spec["temperature"]),
            "loss": "one-way in-batch normalized contrastive cross entropy",
            **estimate["estimator"],
            "mean_loss": float(np.mean(estimate["losses"])),
            "restoration_max_relative_probe_error": estimate[
                "restoration_max_relative_probe_error"
            ],
        },
        "summary": summary,
        "probes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["clip_b32", "minilm_l12"], required=True)
    parser.add_argument("--seed", type=int, default=PAPER_DV_SEED)
    parser.add_argument("--batches", type=int, default=PAPER_DV_BATCHES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, measure_drift(args))
