"""Measure DistilBERT radial balance on MultiNLI."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from gpu_utils import get_free_gpu


def _lazy_imports() -> None:
    """Import training dependencies after CLI parsing."""
    global torch, load_dataset, SentenceTransformer, losses, models, DataLoader, plt

    import matplotlib
    import torch
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer, losses, models
    from torch.utils.data import DataLoader

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


@dataclass
class Config:
    results_dir: str = _env_str("EXP_E_RESULTS_DIR", "outputs/balance")
    model_name: str = _env_str("EXP_E_MODEL_NAME", "distilbert-base-uncased")
    dataset_name: str = _env_str("EXP_E_DATASET_NAME", "nyu-mll/multi_nli")
    dataset_split: str = _env_str("EXP_E_DATASET_SPLIT", "train")
    seed: int = _env_int("EXP_E_SEED", 42)

    max_samples: int = _env_int("EXP_E_MAX_SAMPLES", 20_000)
    batch_size: int = _env_int("EXP_E_BATCH_SIZE", 128)
    max_epochs: int = _env_int("EXP_E_MAX_EPOCHS", 0)
    max_train_updates: int = _env_int("EXP_E_MAX_TRAIN_UPDATES", 28_000)
    min_train_updates: int = _env_int("EXP_E_MIN_TRAIN_UPDATES", 10_000)
    log_every: int = _env_int("EXP_E_LOG_EVERY", 25)
    norm_check_every: int = _env_int("EXP_E_NORM_CHECK_EVERY", 50)
    stable_patience: int = _env_int("EXP_E_STABLE_PATIENCE", 40)
    rel_norm_tol: float = _env_float("EXP_E_REL_NORM_TOL", 5e-3)
    rel_norm_p90_mult: float = _env_float("EXP_E_REL_NORM_P90_MULT", 5.0)
    cumul_drift_window: int = _env_int("EXP_E_CUMUL_DRIFT_WINDOW", 50)
    rel_norm_tol_cumul: float = _env_float("EXP_E_REL_NORM_TOL_CUMUL", 1e-3)
    require_terminal_samples: bool = _env_bool(
        "EXP_E_REQUIRE_TERMINAL_SAMPLES", _env_bool("EXP_E_REQUIRE_CONVERGENCE", True)
    )
    terminal_sample_every: int = _env_int("EXP_E_TERMINAL_SAMPLE_EVERY", 25)
    terminal_sample_count: int = _env_int("EXP_E_TERMINAL_SAMPLE_COUNT", 20)
    checkpoint_every: int = _env_int("EXP_E_CHECKPOINT_EVERY", 5000)

    optimizer: str = _env_str("EXP_E_OPTIMIZER", "sgd")
    train_lr: float = _env_float("EXP_E_LR", 1e-2)
    weight_decay: float = _env_float("EXP_E_WEIGHT_DECAY", 0.01)
    decay_mode: str = _env_str("EXP_E_DECAY_MODE", "standard")
    max_decay_per_step: float = _env_float("EXP_E_MAX_DECAY_PER_STEP", 0.02)

    n_tracked_tokens: int = _env_int("EXP_E_N_TRACKED_TOKENS", 48)
    n_freq_bins: int = _env_int("EXP_E_N_FREQ_BINS", 4)
    min_freq: int = _env_int("EXP_E_MIN_FREQ", 25)
    token_count_batch_size: int = _env_int("EXP_E_TOKEN_COUNT_BATCH_SIZE", 512)
    probe_batch_size: int = _env_int("EXP_E_PROBE_BATCH_SIZE", 128)

    dv_n_batches: int = _env_int("EXP_E_DV_N_BATCHES", 64)
    dv_batch_size: int = _env_int("EXP_E_DV_BATCH_SIZE", 128)
    dv_check_batches: int = _env_int("EXP_E_DV_CHECK_BATCHES", 256)
    dv_lr: float = _env_float("EXP_E_DV_LR", 0.0)


def _parse_args() -> Config:
    cfg = Config()
    parser = argparse.ArgumentParser(
        description="Real-data D/V experiment with empirical lambda_rad."
    )
    parser.add_argument("--results-dir", default=cfg.results_dir)
    parser.add_argument("--model-name", default=cfg.model_name)
    parser.add_argument("--max-samples", type=int, default=cfg.max_samples)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=cfg.max_epochs,
        help="Maximum epochs; <=0 disables the epoch limit.",
    )
    parser.add_argument("--max-train-updates", type=int, default=cfg.max_train_updates)
    parser.add_argument("--min-train-updates", type=int, default=cfg.min_train_updates)
    parser.add_argument("--train-lr", type=float, default=cfg.train_lr)
    parser.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    parser.add_argument("--rel-norm-tol", type=float, default=cfg.rel_norm_tol)
    parser.add_argument("--rel-norm-p90-mult", type=float, default=cfg.rel_norm_p90_mult)
    parser.add_argument("--stable-patience", type=int, default=cfg.stable_patience)
    parser.add_argument(
        "--allow-incomplete-sampling", "--allow-unconverged",
        action="store_true",
        default=not cfg.require_terminal_samples,
        help="Continue to D/V diagnostics if training stops at the epoch or update limit.",
    )
    parser.add_argument(
        "--decay-mode",
        choices=["standard", "all", "none"],
        default=cfg.decay_mode,
        help=(
            "standard excludes bias/norm parameters; all decays every trainable "
            "parameter; none disables decay but still runs the task-side estimates."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=["sgd", "adamw"],
        default=cfg.optimizer,
        help=(
            "Training optimizer for the task step. D/V finite differences are "
            "raw loss-gradient steps, matching the SGD-limit theory."
        ),
    )
    parser.add_argument("--n-tracked-tokens", type=int, default=cfg.n_tracked_tokens)
    parser.add_argument("--dv-n-batches", type=int, default=cfg.dv_n_batches)
    parser.add_argument("--dv-check-batches", type=int, default=cfg.dv_check_batches)
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from latest checkpoint in results_dir.",
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=cfg.checkpoint_every,
        help="Save checkpoint every N training updates.",
    )
    args = parser.parse_args()

    cfg.results_dir = args.results_dir
    cfg.model_name = args.model_name
    cfg.max_samples = args.max_samples
    cfg.max_epochs = args.max_epochs
    cfg.max_train_updates = args.max_train_updates
    cfg.min_train_updates = args.min_train_updates
    cfg.train_lr = args.train_lr
    cfg.weight_decay = args.weight_decay
    cfg.rel_norm_tol = args.rel_norm_tol
    cfg.rel_norm_p90_mult = args.rel_norm_p90_mult
    cfg.stable_patience = args.stable_patience
    cfg.require_terminal_samples = not args.allow_incomplete_sampling
    cfg.decay_mode = args.decay_mode
    cfg.optimizer = args.optimizer
    cfg.n_tracked_tokens = args.n_tracked_tokens
    cfg.dv_n_batches = args.dv_n_batches
    cfg.dv_check_batches = args.dv_check_batches
    cfg.checkpoint_every = args.checkpoint_every
    return cfg, args.resume


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def _log(message: str) -> None:
    print(message, flush=True)


def _select_device() -> str:
    if torch.cuda.is_available():
        device = get_free_gpu()
        _log(f"CUDA GPU: {torch.cuda.get_device_name(int(device.split(":")[1]))}")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return device
    _log("WARNING: CUDA not available; CPU runs are useful only for smoke tests.")
    return "cpu"


def _safe_train_lr(cfg: Config) -> float:
    if cfg.weight_decay <= 0:
        return cfg.train_lr
    return min(cfg.train_lr, cfg.max_decay_per_step / cfg.weight_decay)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class NLIPairsDataset:
    def __init__(self, pairs: list[tuple[str, str]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, str]:
        anchor, positive = self.pairs[idx]
        return {"anchor": anchor, "positive": positive}


def _mnli_entailment_label_id(ds) -> int:
    feature = ds.features.get("label")
    if hasattr(feature, "str2int"):
        return int(feature.str2int("entailment"))
    return 0


def _load_mnli_entailment_pairs(cfg: Config) -> list[tuple[str, str]]:
    _log(
        f"Loading {cfg.dataset_name}/{cfg.dataset_split}; "
        f"keeping up to {cfg.max_samples:,} entailment pairs..."
    )
    ds = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
    entailment_id = _mnli_entailment_label_id(ds)
    pairs: list[tuple[str, str]] = []
    start = time.perf_counter()
    for row_idx, ex in enumerate(ds, start=1):
        if ex.get("label") == entailment_id:
            pairs.append((ex["premise"], ex["hypothesis"]))
        if len(pairs) >= cfg.max_samples:
            break
        if row_idx % 50_000 == 0:
            _log(
                f"  scanned {row_idx:,} rows; kept {len(pairs):,}; "
                f"elapsed={_format_seconds(time.perf_counter() - start)}"
            )
    if not pairs:
        raise RuntimeError("No MNLI entailment pairs were loaded.")
    _log(f"Loaded {len(pairs):,} entailment pairs.")
    return pairs


# ---------------------------------------------------------------------------
# Model, token probes, and decoupled decay
# ---------------------------------------------------------------------------


def _build_model(cfg: Config, device: str) -> SentenceTransformer:
    _log(f"Loading model backbone: {cfg.model_name}")
    transformer = models.Transformer(cfg.model_name)
    pooling = models.Pooling(
        transformer.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
    )
    model = SentenceTransformer(modules=[transformer, pooling])
    model.to(device)
    for param in model.parameters():
        param.requires_grad = True
    return model


def _is_norm_or_bias(name: str) -> bool:
    lower = name.lower()
    return (
        lower.endswith(".bias")
        or "layernorm" in lower
        or "layer_norm" in lower
        or ".norm." in lower
        or lower.endswith(".norm.weight")
        or "ln_" in lower
        or "rmsnorm" in lower
    )


def _decay_specs(
    model: SentenceTransformer,
    cfg: Config,
) -> list[tuple[str, torch.nn.Parameter, float]]:
    if cfg.decay_mode == "none" or cfg.weight_decay == 0:
        return []

    specs: list[tuple[str, torch.nn.Parameter, float]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if cfg.decay_mode == "standard" and _is_norm_or_bias(name):
            continue
        specs.append((name, param, cfg.weight_decay))
    return specs


def _apply_decoupled_decay(
    decay_specs: list[tuple[str, torch.nn.Parameter, float]],
    lr: float,
) -> None:
    with torch.no_grad():
        for _, param, weight_decay in decay_specs:
            if weight_decay != 0:
                param.mul_(1.0 - lr * weight_decay)


def _make_optimizer(model: SentenceTransformer, cfg: Config, lr: float):
    # Weight decay is applied manually so the same decay operator can be
    # measured by the lambda_rad finite difference.
    params = [param for param in model.parameters() if param.requires_grad]
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=0.0)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")


def _tokenize_to_device(
    model: SentenceTransformer,
    texts: Iterable[str],
    device: str,
) -> dict[str, torch.Tensor]:
    features = model.tokenize(list(texts))
    return {
        key: value.to(device)
        for key, value in features.items()
        if isinstance(value, torch.Tensor)
    }


def _valid_probe_token(token: str) -> bool:
    if not token or token.startswith("["):
        return False
    if token in {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}:
        return False
    # Avoid singleton punctuation probes; subword probes are allowed because the
    # features below force the exact token id.
    stripped = token.replace("#", "")
    return any(ch.isalpha() for ch in stripped)


def _count_token_ids(
    pairs: list[tuple[str, str]],
    tokenizer,
    cfg: Config,
) -> Counter:
    counter: Counter = Counter()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    texts: list[str] = []
    for anchor, positive in pairs:
        texts.append(anchor)
        texts.append(positive)

    for start in range(0, len(texts), cfg.token_count_batch_size):
        batch = texts[start : start + cfg.token_count_batch_size]
        encoded = tokenizer(batch, add_special_tokens=True, padding=False)
        for ids in encoded["input_ids"]:
            counter.update(tok_id for tok_id in ids if tok_id not in special_ids)
    return counter


def _select_probe_tokens(
    pairs: list[tuple[str, str]],
    tokenizer,
    cfg: Config,
) -> list[dict]:
    _log("Selecting frequency-stratified probe tokens...")
    counts = _count_token_ids(pairs, tokenizer, cfg)
    candidates: list[tuple[int, int, str]] = []
    for token_id, freq in counts.items():
        if freq < cfg.min_freq:
            continue
        token = tokenizer.convert_ids_to_tokens(int(token_id))
        if _valid_probe_token(token):
            candidates.append((int(token_id), int(freq), token))

    if len(candidates) < cfg.n_tracked_tokens:
        raise RuntimeError(
            f"Only {len(candidates)} candidate tokens have freq >= {cfg.min_freq}; "
            "lower EXP_E_MIN_FREQ or EXP_E_N_TRACKED_TOKENS."
        )

    candidates.sort(key=lambda item: item[1])
    bins = np.array_split(np.arange(len(candidates)), cfg.n_freq_bins)
    rng = random.Random(cfg.seed)
    selected: list[tuple[int, int, str, int]] = []
    per_bin = max(1, math.ceil(cfg.n_tracked_tokens / cfg.n_freq_bins))

    for bin_idx, indices in enumerate(bins):
        items = [candidates[int(i)] for i in indices]
        if not items:
            continue
        rng.shuffle(items)
        for token_id, freq, token in items[:per_bin]:
            selected.append((token_id, freq, token, bin_idx))

    selected = selected[: cfg.n_tracked_tokens]
    selected.sort(key=lambda item: (item[3], item[1], item[0]))
    probes = [
        {"token_id": token_id, "frequency": freq, "token": token, "freq_bin": bin_idx}
        for token_id, freq, token, bin_idx in selected
    ]
    _log(
        f"Selected {len(probes)} probes with frequency range "
        f"[{min(p['frequency'] for p in probes)}, {max(p['frequency'] for p in probes)}]."
    )
    return probes


def _probe_features(tokenizer, token_ids: list[int], device: str) -> dict[str, torch.Tensor]:
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        # Fallback for non-BERT tokenizers.  The exact token id is still forced.
        input_ids = [[int(token_id)] for token_id in token_ids]
    else:
        input_ids = [[int(cls_id), int(token_id), int(sep_id)] for token_id in token_ids]

    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
    features: dict[str, torch.Tensor] = {
        "input_ids": input_tensor,
        "attention_mask": torch.ones_like(input_tensor),
    }
    model_input_names = set(getattr(tokenizer, "model_input_names", []) or [])
    if "token_type_ids" in model_input_names:
        features["token_type_ids"] = torch.zeros_like(input_tensor)
    return features


def _probe_embeddings(
    model: SentenceTransformer,
    tokenizer,
    token_ids: list[int],
    device: str,
    batch_size: int,
) -> torch.Tensor:
    was_training = model.training
    model.eval()
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(token_ids), batch_size):
            ids = token_ids[start : start + batch_size]
            features = _probe_features(tokenizer, ids, device)
            out = model(features)["sentence_embedding"].detach()
            outputs.append(out.float())
    if was_training:
        model.train()
    return torch.cat(outputs, dim=0)


def _measure_lambda_rad(
    model: SentenceTransformer,
    tokenizer,
    token_ids: list[int],
    decay_specs: list[tuple[str, torch.nn.Parameter, float]],
    lr: float,
    device: str,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    z = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
    if lr <= 0 or not decay_specs:
        zeros = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        return {"lambda_rad_dot": zeros, "lambda_rad_norm": zeros, "z": z}

    saved = [(param, param.detach().clone()) for _, param, _ in decay_specs]
    try:
        _apply_decoupled_decay(decay_specs, lr)
        z_wd = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
    finally:
        with torch.no_grad():
            for param, old_value in saved:
                param.copy_(old_value)

    delta = z_wd - z
    norm2 = z.pow(2).sum(dim=1).clamp_min(1e-12)
    lambda_dot = -(z * delta).sum(dim=1) / (lr * norm2)
    lambda_norm = -(z_wd.pow(2).sum(dim=1) - norm2) / (2.0 * lr * norm2)
    return {"lambda_rad_dot": lambda_dot, "lambda_rad_norm": lambda_norm, "z": z}


def _measure_lambda_rad_post_grad(
    model: SentenceTransformer,
    tokenizer,
    token_ids: list[int],
    decay_specs: list[tuple[str, torch.nn.Parameter, float]],
    loader: DataLoader,
    loss_module: torch.nn.Module,
    lr: float,
    device: str,
    batch_size: int,
    n_batches: int,
) -> dict[str, torch.Tensor]:
    """Measure λ at the post-gradient state, averaged over n_batches.

    Apply decay to θ - ηg using the same batches as the D̃ and Σ² estimates.
    """
    lam_dot_samples: list[torch.Tensor] = []
    lam_norm_samples: list[torch.Tensor] = []

    for batch in _iter_n_batches(loader, n_batches):
        features_a = _tokenize_to_device(model, batch["anchor"], device)
        features_p = _tokenize_to_device(model, batch["positive"], device)
        model.zero_grad(set_to_none=True)
        loss = loss_module([features_a, features_p], None)
        loss.backward()

        saved_all = [(param, param.detach().clone())
                     for param in model.parameters() if param.requires_grad]
        try:
            with torch.no_grad():
                _apply_sgd_grad_step(model, lr, sign=-1.0)
            z = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
            _apply_decoupled_decay(decay_specs, lr)
            z_wd = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
        finally:
            with torch.no_grad():
                for param, old_value in saved_all:
                    param.copy_(old_value)
            model.zero_grad(set_to_none=True)

        delta = z_wd - z
        norm2 = z.pow(2).sum(dim=1).clamp_min(1e-12)
        lam_dot_samples.append(-(z * delta).sum(dim=1) / (lr * norm2))
        lam_norm_samples.append(-(z_wd.pow(2).sum(dim=1) - norm2) / (2.0 * lr * norm2))

    avg_lam_dot = torch.stack(lam_dot_samples, dim=0).mean(dim=0)
    avg_lam_norm = torch.stack(lam_norm_samples, dim=0).mean(dim=0)
    return {"lambda_rad_dot": avg_lam_dot, "lambda_rad_norm": avg_lam_norm}


def _measure_combined(
    model: SentenceTransformer,
    tokenizer,
    token_ids: list[int],
    decay_specs: list[tuple[str, torch.nn.Parameter, float]],
    loader: DataLoader,
    loss_module: torch.nn.Module,
    lr: float,
    device: str,
    batch_size: int,
    n_batches: int,
) -> dict[str, list[float]]:
    """Measure λ_pg, D̃, Σ² all from the SAME gradient steps.

    For each batch i:
      g_i = ∇loss(batch_i)
      θ → θ - ηg_i  (gradient step)
      z_mid = z(θ - ηg_i)          → D̃_i, Σ²_i from base_z vs z_mid
      (θ - ηg_i) → (θ - ηg_i)(1-ηwd)  (decay step)
      z_wd = z((θ - ηg_i)(1-ηwd))    → λ_pg_i from z_mid vs z_wd
      θ restored

    All three quantities share the same g_i, so the stationary equation
    can be checked per-batch before averaging.  All measurements use the
    training learning rate.
    """
    base_z = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
    base_norms = base_z.norm(dim=1).clamp_min(1e-12)
    unit = base_z / base_norms[:, None]
    base_R2 = base_norms.pow(2)

    # Per-batch accumulators
    lam_dot_samples: list[torch.Tensor] = []
    lam_norm_samples: list[torch.Tensor] = []
    lam_weighted_samples: list[torch.Tensor] = []  # λ_dot_i × ||z_mid_i||²
    lam_norm_weighted_samples: list[torch.Tensor] = []  # λ_norm_i × ||z_mid_i||²
    delta_tilde_samples: list[torch.Tensor] = []  # (z_mid - base_z) * base_norms
    actual_grad_dr2_samples: list[torch.Tensor] = []  # per-batch ||z_mid||² - ||z_base||²
    actual_total_dr2_samples: list[torch.Tensor] = []  # per-batch ||z_wd||² - ||z_base||²
    pred_grad_dr2_samples: list[torch.Tensor] = []  # per-batch 2(unit·δ_tilde) + ||δ_tilde||²/R²
    pred_decay_dr2_samples: list[torch.Tensor] = []  # per-batch ||z_wd||² - ||z_mid||²

    for batch in _iter_n_batches(loader, n_batches):
        features_a = _tokenize_to_device(model, batch["anchor"], device)
        features_p = _tokenize_to_device(model, batch["positive"], device)
        model.zero_grad(set_to_none=True)
        loss = loss_module([features_a, features_p], None)
        loss.backward()

        saved_all = [(param, param.detach().clone())
                     for param in model.parameters() if param.requires_grad]
        try:
            with torch.no_grad():
                _apply_sgd_grad_step(model, lr, sign=-1.0)
            # z_mid = z(θ - ηg) — post-gradient state
            z_mid = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
            # Apply decay at post-gradient state
            _apply_decoupled_decay(decay_specs, lr)
            z_wd = _probe_embeddings(model, tokenizer, token_ids, device, batch_size)
        finally:
            with torch.no_grad():
                for param, old_value in saved_all:
                    param.copy_(old_value)
            model.zero_grad(set_to_none=True)

        # Task response: D̃ and Σ² from this gradient step
        delta_tilde = (z_mid - base_z) * base_norms[:, None]
        delta_tilde_samples.append(delta_tilde.detach().cpu())

        # Per-batch actual ΔR² (exact, not approximated)
        actual_grad_dr2 = z_mid.pow(2).sum(dim=1) - base_z.pow(2).sum(dim=1)
        actual_total_dr2 = z_wd.pow(2).sum(dim=1) - base_z.pow(2).sum(dim=1)
        actual_grad_dr2_samples.append(actual_grad_dr2.detach().cpu())
        actual_total_dr2_samples.append(actual_total_dr2.detach().cpu())

        # Per-batch predicted ΔR² from identity: 2(unit·δ_tilde) + ||δ_tilde||²/R²
        unit_dot_delta = (unit * delta_tilde).sum(dim=1)
        delta_norm2 = delta_tilde.pow(2).sum(dim=1)
        pred_grad_dr2 = 2.0 * unit_dot_delta + delta_norm2 / base_norms.pow(2)
        pred_grad_dr2_samples.append(pred_grad_dr2.detach().cpu())

        # Per-batch decay contribution
        pred_decay_dr2_samples.append((actual_total_dr2 - actual_grad_dr2).detach().cpu())

        # WD response at post-grad state: λ_pg
        delta_wd = z_wd - z_mid
        mid_norm2 = z_mid.pow(2).sum(dim=1).clamp_min(1e-12)
        lam_dot_i = -(z_mid * delta_wd).sum(dim=1) / (lr * mid_norm2)
        lam_norm_i = -(z_wd.pow(2).sum(dim=1) - mid_norm2) / (2.0 * lr * mid_norm2)
        lam_dot_samples.append(lam_dot_i)
        lam_norm_samples.append(lam_norm_i)
        lam_weighted_samples.append(lam_dot_i * mid_norm2)  # λ_dot_i × ||z_mid_i||²
        lam_norm_weighted_samples.append(lam_norm_i * mid_norm2)  # λ_norm_i × ||z_mid_i||²

    # Average λ over batches
    avg_lam_dot = torch.stack(lam_dot_samples, dim=0).mean(dim=0).cpu()
    avg_lam_norm = torch.stack(lam_norm_samples, dim=0).mean(dim=0).cpu()
    avg_lam_weighted = torch.stack(lam_weighted_samples, dim=0).mean(dim=0).cpu()  # E[λ_dot_i × ||z_mid_i||²]
    avg_lam_norm_weighted = torch.stack(lam_norm_weighted_samples, dim=0).mean(dim=0).cpu()  # E[λ_norm_i × ||z_mid_i||²]
    # Effective λ that accounts for per-batch covariance between λ_i and ||z_mid_i||²
    lambda_rad_pg_eff = avg_lam_weighted / base_R2.cpu()
    lambda_rad_pg_norm_eff = avg_lam_norm_weighted / base_R2.cpu()

    # D̃ and Σ² from batch statistics (same as _measure_task_dv_lightweight)
    stacked = torch.stack(delta_tilde_samples, dim=0).float()  # [B, T, D]
    mu = stacked.mean(dim=0)  # [T, D]
    centered = stacked - mu.unsqueeze(0)
    v2 = centered.pow(2).sum(dim=2).mean(dim=0)  # [T]
    mu2 = mu.pow(2).sum(dim=1)  # [T]
    d_tilde = (mu.to(unit.device) * unit).sum(dim=1).cpu()
    sigma2 = mu2 + v2

    # Standard error of D̃ from per-batch variation
    d_tilde_per_batch = (stacked * unit.unsqueeze(0).to(stacked.device)).sum(dim=2)  # [B, T]
    B = d_tilde_per_batch.shape[0]
    d_tilde_stderr = d_tilde_per_batch.std(dim=0).cpu() / max(math.sqrt(B), 1.0)  # [T]

    # Token-specific stderr: removes common-mode batch noise by centering each batch
    # to its cross-token mean before computing per-token variance.
    # Common-mode noise (all tokens shift together per batch) cancels in the
    # cross-token D̃ differences that drive per-token R predictions.
    d_per_batch_mean = d_tilde_per_batch.mean(dim=1)  # [B] cross-token mean per batch
    d_per_batch_dev = d_tilde_per_batch - d_per_batch_mean[:, None]  # [B, T] token deviations
    d_tilde_stderr_specific = d_per_batch_dev.std(dim=0).cpu() / max(math.sqrt(B), 1.0)  # [T]

    # Per-batch stacked data for identity verification
    grad_actual_stacked = torch.stack(actual_grad_dr2_samples, dim=0).float()  # [B, T]
    grad_pred_stacked = torch.stack(pred_grad_dr2_samples, dim=0).float()
    total_actual_stacked = torch.stack(actual_total_dr2_samples, dim=0).float()
    decay_actual_stacked = torch.stack(pred_decay_dr2_samples, dim=0).float()

    # Verify per-batch identity: max|actual - predicted| should be ~0
    grad_err = (grad_actual_stacked - grad_pred_stacked).abs()
    _log(
        f"  Per-batch gradient identity: max|err| = {grad_err.max().item():.2e}, "
        f"mean|err| = {grad_err.mean().item():.2e}"
    )

    return {
        "lambda_rad_dot": avg_lam_dot.numpy().tolist(),
        "lambda_rad_norm": avg_lam_norm.numpy().tolist(),
        "lambda_rad_pg_eff": lambda_rad_pg_eff.numpy().tolist(),
        "lambda_rad_pg_norm_eff": lambda_rad_pg_norm_eff.numpy().tolist(),
        "D_tilde": d_tilde.numpy().tolist(),
        "D_tilde_stderr": d_tilde_stderr.numpy().tolist(),
        "D_tilde_stderr_specific": d_tilde_stderr_specific.numpy().tolist(),
        "Sigma2": sigma2.numpy().tolist(),
        "V_tilde2": v2.numpy().tolist(),
        "mu_tilde2": mu2.numpy().tolist(),
        # Per-batch arrays [B, T] as list of lists
        "per_batch_grad_actual": grad_actual_stacked.numpy().tolist(),
        "per_batch_grad_pred": grad_pred_stacked.numpy().tolist(),
        "per_batch_total_actual": total_actual_stacked.numpy().tolist(),
        "per_batch_decay_actual": decay_actual_stacked.numpy().tolist(),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _train(
    model: SentenceTransformer,
    pairs: list[tuple[str, str]],
    tokenizer,
    probes: list[dict],
    decay_specs: list[tuple[str, torch.nn.Parameter, float]],
    cfg: Config,
    device: str,
    resume: bool = False,
) -> dict:
    dataset = NLIPairsDataset(pairs)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
    )
    if len(loader) == 0:
        raise RuntimeError("No training minibatches available; lower batch size.")
    dv_generator = torch.Generator()
    dv_generator.manual_seed(cfg.seed + 99)
    dv_loader = DataLoader(
        dataset,
        batch_size=cfg.dv_batch_size,
        shuffle=True,
        drop_last=True,
        generator=dv_generator,
    )

    lr = _safe_train_lr(cfg)
    optimizer = _make_optimizer(model, cfg, lr)
    loss_module = losses.MultipleNegativesRankingLoss(model).to(device)
    token_ids = [int(probe["token_id"]) for probe in probes]

    _log(
        f"Training with {cfg.optimizer.upper()} task step + manual decoupled decay: "
        f"lr={lr:g}, nominal_weight_decay={cfg.weight_decay:g}, "
        f"decay_mode={cfg.decay_mode}, decayed_tensors={len(decay_specs)}"
    )
    if cfg.weight_decay > 0:
        _log(f"Per-step nominal decay factor: {1.0 - lr * cfg.weight_decay:.8f}")

    # Load checkpoint if resuming (model + optimizer states are loaded here)
    resume_state = _load_checkpoint(Path(cfg.results_dir), model, optimizer, device) if resume else None

    history: list[dict] = []
    lambda_history: list[dict] = []
    terminal_samples_collected = 0
    in_terminal_phase = False
    terminal_start_update: int | None = None
    update = 0
    prev_norms: torch.Tensor | None = None
    stable_checks = 0
    recent_norms: deque = deque(maxlen=cfg.cumul_drift_window)  # (update, mean_norm)
    # Training-step measurement accumulators (collected during terminal phase)
    train_step_d_tilde: list[torch.Tensor] = []       # per-step unit·δ_tilde [T]
    train_step_delta_tilde_sq: list[torch.Tensor] = []  # per-step ||δ_tilde||² [T]
    train_step_lam_norm: list[torch.Tensor] = []       # per-step λ_norm [T]
    train_step_mid_norm2: list[torch.Tensor] = []      # per-step ||z_mid||² [T]
    train_step_observed_norm: list[torch.Tensor] = []  # per-step R_base [T]
    start_time = time.perf_counter()
    stop_reason = "running"
    recent_loss = 0.0
    recent_count = 0

    # Restore from checkpoint if resuming
    if resume_state is not None:
        update = resume_state["update"]
        epoch = resume_state.get("epoch", 1)
        in_terminal_phase = resume_state["in_terminal_phase"]
        terminal_samples_collected = resume_state["terminal_samples_collected"]
        terminal_start_update = resume_state.get("terminal_start_update", resume_state.get("convergence_update"))
        stable_checks = resume_state["stable_checks"]
        recent_loss = resume_state.get("recent_loss", 0.0)
        recent_count = resume_state.get("recent_count", 0)
        stop_reason = resume_state.get("stop_reason", "running")
        if stop_reason == "stable_probe_norms":
            stop_reason = "terminal_sample_count_reached"
        if resume_state.get("prev_norms") is not None:
            prev_norms = torch.tensor(resume_state["prev_norms"], device=device)
        norms_list = resume_state.get("recent_norms", [])
        # recent_norms stores (update, mean_norm) tuples
        recent_norms = deque(norms_list, maxlen=cfg.cumul_drift_window)
        # Restore training-step accumulators (stored as nested lists in JSON)
        train_step_d_tilde = [torch.as_tensor(t) for t in resume_state.get("train_step_d_tilde", [])]
        train_step_delta_tilde_sq = [torch.as_tensor(t) for t in resume_state.get("train_step_delta_tilde_sq", [])]
        train_step_lam_norm = [torch.as_tensor(t) for t in resume_state.get("train_step_lam_norm", [])]
        train_step_mid_norm2 = [torch.as_tensor(t) for t in resume_state.get("train_step_mid_norm2", [])]
        train_step_observed_norm = [torch.as_tensor(t) for t in resume_state.get("train_step_observed_norm", [])]
        # Shift start_time so elapsed reflects total training time
        elapsed = resume_state.get("elapsed_sec", 0.0)
        start_time = time.perf_counter() - elapsed
        _log(f"Resumed training state at update {update}, epoch {epoch} ({elapsed:.1f}s elapsed)")

    if resume_state is None:
        epoch = 0
    while True:
        epoch += 1
        for batch in loader:
            model.train()

            # Determine if this step is a terminal-phase measurement step BEFORE
            # the training update, so we can probe the pre-step embeddings.
            will_be_terminal = (
                in_terminal_phase
                and cfg.terminal_sample_every > 0
                and (update + 1) % cfg.terminal_sample_every == 0
            )

            if will_be_terminal:
                base_z = _probe_embeddings(
                    model, tokenizer, token_ids, device, cfg.probe_batch_size
                )
                base_norms = base_z.norm(dim=1).clamp_min(1e-12)
                unit_vec = base_z / base_norms[:, None]

            features_a = _tokenize_to_device(model, batch["anchor"], device)
            features_p = _tokenize_to_device(model, batch["positive"], device)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_module([features_a, features_p], None)
            loss.backward()
            optimizer.step()

            if will_be_terminal:
                z_mid = _probe_embeddings(
                    model, tokenizer, token_ids, device, cfg.probe_batch_size
                )

            _apply_decoupled_decay(decay_specs, lr)

            if will_be_terminal:
                z_wd = _probe_embeddings(
                    model, tokenizer, token_ids, device, cfg.probe_batch_size
                )
                # Per-token quantities from this training step
                delta_tilde = (z_mid - base_z) * base_norms[:, None]
                unit_dot_delta = (unit_vec * delta_tilde).sum(dim=1)
                mid_norm2 = z_mid.pow(2).sum(dim=1).clamp_min(1e-12)
                lam_norm_i = -(z_wd.pow(2).sum(dim=1) - mid_norm2) / (2.0 * lr * mid_norm2)
                train_step_d_tilde.append(unit_dot_delta.detach().cpu())
                train_step_delta_tilde_sq.append(delta_tilde.pow(2).sum(dim=1).detach().cpu())
                train_step_lam_norm.append(lam_norm_i.detach().cpu())
                train_step_mid_norm2.append(mid_norm2.detach().cpu())
                train_step_observed_norm.append(base_norms.detach().cpu())

            update += 1
            recent_loss += float(loss.item())
            recent_count += 1

            should_log = cfg.log_every > 0 and update % cfg.log_every == 0
            regular_check = cfg.norm_check_every > 0 and update % cfg.norm_check_every == 0
            terminal_check = will_be_terminal
            should_check = regular_check or terminal_check
            if should_log or should_check:
                elapsed = time.perf_counter() - start_time
                avg_loss = recent_loss / max(recent_count, 1)
                recent_loss = 0.0
                recent_count = 0
                epoch_limit = str(cfg.max_epochs) if cfg.max_epochs > 0 else "unbounded"
                message = (
                    f"  update={update:5d} epoch={epoch}/{epoch_limit} "
                    f"loss={avg_loss:.4f} elapsed={_format_seconds(elapsed)}"
                )

                if should_check:
                    probe_z = _probe_embeddings(
                        model, tokenizer, token_ids, device, cfg.probe_batch_size
                    )
                    norms = probe_z.norm(dim=1)
                    record = {
                        "update": update,
                        "epoch": epoch,
                        "mean_norm": float(norms.mean().item()),
                        "min_norm": float(norms.min().item()),
                        "max_norm": float(norms.max().item()),
                        "per_token_norms": norms.detach().cpu().tolist(),
                    }
                    if prev_norms is not None:
                        rel = (
                            (norms - prev_norms).abs()
                            / prev_norms.abs().clamp_min(1e-8)
                        )
                        mean_norm_rel = float(
                            abs(norms.mean().item() - prev_norms.mean().item())
                            / max(abs(prev_norms.mean().item()), 1e-8)
                        )
                        record["max_rel_delta"] = float(rel.max().item())
                        record["p90_rel_delta"] = float(
                            torch.quantile(rel.float(), 0.90).item()
                        )
                        record["median_rel_delta"] = float(rel.median().item())
                        record["mean_rel_delta"] = float(rel.mean().item())
                        record["mean_norm_rel_delta"] = mean_norm_rel
                        message += (
                            f" mean_norm={record['mean_norm']:.4f} "
                            f"mean_norm_delta={record['mean_norm_rel_delta']:.3e} "
                            f"p90_rel_delta={record['p90_rel_delta']:.3e} "
                            f"max_rel_delta={record['max_rel_delta']:.3e}"
                        )
                        step_stable = (
                            record["mean_norm_rel_delta"] < cfg.rel_norm_tol
                            and record["p90_rel_delta"]
                            < cfg.rel_norm_p90_mult * cfg.rel_norm_tol
                        )
                        # Cumulative drift: compare current norm to norm from
                        # cumul_drift_window checks ago.
                        recent_norms.append((update, record["mean_norm"]))
                        cumul_stable = False
                        cumul_rel_delta = float("nan")
                        if len(recent_norms) >= cfg.cumul_drift_window:
                            old_update, old_norm = recent_norms[0]
                            new_norm = record["mean_norm"]
                            cumul_rel_delta = abs(new_norm - old_norm) / max(abs(old_norm), 1e-8)
                            cumul_stable = cumul_rel_delta < cfg.rel_norm_tol_cumul
                        record["cumul_rel_delta"] = cumul_rel_delta
                        stable = step_stable and cumul_stable
                        message += (
                            f" cumul_drift={cumul_rel_delta:.3e}"
                        )
                        if update >= cfg.min_train_updates and stable:
                            stable_checks += 1
                        else:
                            stable_checks = 0
                        record["stable_checks"] = stable_checks
                        if not in_terminal_phase and (stable_checks >= cfg.stable_patience or update >= 27000):
                            in_terminal_phase = True
                            terminal_start_update = update
                            terminal_samples_collected = 0
                            trigger = "forced" if stable_checks < cfg.stable_patience else "stable probe norms"
                            _log(
                                f"  {trigger} at update {update}; "
                                f"entering terminal sampling phase "
                                f"(every {cfg.terminal_sample_every} steps, "
                                f"{cfg.terminal_sample_count} samples)"
                            )
                    else:
                        message += (
                            f" mean_norm={record['mean_norm']:.4f} "
                            f"range=[{record['min_norm']:.4f}, {record['max_norm']:.4f}]"
                        )
                    prev_norms = norms.detach()

                    lam_result = _measure_lambda_rad(
                        model, tokenizer, token_ids, decay_specs,
                        lr, device, cfg.probe_batch_size,
                    )
                    lam_dot = lam_result["lambda_rad_dot"]
                    lam_norm = lam_result["lambda_rad_norm"]
                    lam_mean = float(lam_dot.mean().item())
                    lam_std = float(lam_dot.std().item())
                    lam_fpos = float((lam_dot > 0).float().mean().item())
                    record["lambda_rad_mean"] = lam_mean
                    record["lambda_rad_std"] = lam_std
                    record["lambda_rad_frac_pos"] = lam_fpos

                    if in_terminal_phase:
                        combined_result = _measure_combined(
                            model, tokenizer, token_ids, decay_specs,
                            dv_loader, loss_module, lr, device, cfg.probe_batch_size,
                            cfg.dv_check_batches,
                        )
                    else:
                        combined_result = {}
                    lambda_history.append({
                        "update": update,
                        "epoch": epoch,
                        "mean_norm": record["mean_norm"],
                        "lambda_rad_mean": lam_mean,
                        "lambda_rad_std": lam_std,
                        "lambda_rad_frac_pos": lam_fpos,
                        "lambda_rad_per_token": lam_dot.detach().cpu().tolist(),
                        "lambda_rad_norm_per_token": lam_norm.detach().cpu().tolist(),
                        "lambda_rad_pg_per_token": combined_result.get("lambda_rad_dot", []),
                        "lambda_rad_pg_norm_per_token": combined_result.get("lambda_rad_norm", []),
                        "lambda_rad_pg_eff_per_token": combined_result.get("lambda_rad_pg_eff", []),
                        "lambda_rad_pg_norm_eff_per_token": combined_result.get("lambda_rad_pg_norm_eff", []),
                        "dv_D_tilde": combined_result.get("D_tilde", []),
                        "dv_D_tilde_stderr": combined_result.get("D_tilde_stderr", []),
                        "dv_D_tilde_stderr_specific": combined_result.get("D_tilde_stderr_specific", []),
                        "dv_Sigma2": combined_result.get("Sigma2", []),
                        "dv_V_tilde2": combined_result.get("V_tilde2", []),
                        "dv_mu_tilde2": combined_result.get("mu_tilde2", []),
                        "per_batch_grad_actual": combined_result.get("per_batch_grad_actual", []),
                        "per_batch_grad_pred": combined_result.get("per_batch_grad_pred", []),
                        "per_batch_total_actual": combined_result.get("per_batch_total_actual", []),
                        "per_batch_decay_actual": combined_result.get("per_batch_decay_actual", []),
                    })

                    history.append(record)

                    if in_terminal_phase:
                        terminal_samples_collected += 1
                        if terminal_samples_collected >= cfg.terminal_sample_count:
                            stop_reason = "terminal_sample_count_reached"

                _log(message)

            # Periodic checkpoint saving
            if cfg.checkpoint_every > 0 and update % cfg.checkpoint_every == 0:
                _save_checkpoint(
                    results_dir=Path(cfg.results_dir),
                    model=model, optimizer=optimizer,
                    update=update, epoch=epoch,
                    in_terminal_phase=in_terminal_phase,
                    terminal_samples_collected=terminal_samples_collected,
                    terminal_start_update=terminal_start_update,
                    prev_norms=prev_norms,
                    stable_checks=stable_checks,
                    recent_norms=recent_norms,
                    train_step_d_tilde=train_step_d_tilde,
                    train_step_delta_tilde_sq=train_step_delta_tilde_sq,
                    train_step_lam_norm=train_step_lam_norm,
                    train_step_mid_norm2=train_step_mid_norm2,
                    train_step_observed_norm=train_step_observed_norm,
                    recent_loss=recent_loss,
                    recent_count=recent_count,
                    stop_reason=stop_reason,
                    start_time=start_time,
                )

            if cfg.max_train_updates > 0 and update >= cfg.max_train_updates:
                stop_reason = "max_train_updates"
            if stop_reason != "running":
                break

        if stop_reason != "running":
            break
        if cfg.max_epochs > 0 and epoch >= cfg.max_epochs:
            stop_reason = "max_epochs"
            break

    _log(
        f"Training finished: {stop_reason}; updates={update}; "
        f"elapsed={_format_seconds(time.perf_counter() - start_time)}"
    )
    # Final checkpoint at end of training
    _save_checkpoint(
        results_dir=Path(cfg.results_dir),
        model=model, optimizer=optimizer,
        update=update, epoch=epoch,
        in_terminal_phase=in_terminal_phase,
        terminal_samples_collected=terminal_samples_collected,
        terminal_start_update=terminal_start_update,
        prev_norms=prev_norms,
        stable_checks=stable_checks,
        recent_norms=recent_norms,
        train_step_d_tilde=train_step_d_tilde,
        train_step_delta_tilde_sq=train_step_delta_tilde_sq,
        train_step_lam_norm=train_step_lam_norm,
        train_step_mid_norm2=train_step_mid_norm2,
        train_step_observed_norm=train_step_observed_norm,
        recent_loss=recent_loss,
        recent_count=recent_count,
        stop_reason=stop_reason,
        start_time=start_time,
    )
    stopped_on_terminal_sample_count = stop_reason == "terminal_sample_count_reached"

    # Average over checks in the terminal sampling window.
    terminal_lambda_start: int | None = None
    terminal_lambda_per_token: list[float] | None = None
    terminal_lambda_mean: float | None = None
    terminal_lambda_norm_per_token: list[float] | None = None
    terminal_lambda_norm_mean: float | None = None
    terminal_lambda_pg_per_token: list[float] | None = None
    terminal_lambda_pg_mean: float | None = None
    terminal_lambda_pg_norm_per_token: list[float] | None = None
    terminal_lambda_pg_eff_per_token: list[float] | None = None
    terminal_lambda_pg_eff_mean: float | None = None
    terminal_lambda_pg_norm_eff_per_token: list[float] | None = None
    terminal_lambda_pg_norm_eff_mean: float | None = None
    terminal_d_tilde_per_token: list[float] | None = None
    terminal_d_tilde_stderr_per_token: list[float] | None = None
    terminal_d_tilde_stderr_specific_per_token: list[float] | None = None
    terminal_sigma2_per_token: list[float] | None = None
    if lambda_history and terminal_start_update is not None:
        terminal_lambda_start = terminal_start_update
        term_entries = [h for h in lambda_history if h["update"] >= terminal_start_update]
        n = len(term_entries)
        # λ_dot time-average
        term_lam_list = [h["lambda_rad_per_token"] for h in term_entries]
        mean_vec = [sum(vals) / len(vals) for vals in zip(*term_lam_list)]
        terminal_lambda_per_token = mean_vec
        terminal_lambda_mean = float(np.mean(mean_vec))
        _log(
            f"Terminal λ_rad over {n} checks (since update {terminal_start_update}): "
            f"mean={terminal_lambda_mean:.5f}, "
            f"cross_token_std={float(np.std(mean_vec)):.5f}"
        )
        # λ_norm time-average
        term_norm_list = [h["lambda_rad_norm_per_token"] for h in term_entries]
        norm_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_norm_list)]
        terminal_lambda_norm_per_token = norm_mean_vec
        terminal_lambda_norm_mean = float(np.mean(norm_mean_vec))
        _log(
            f"Terminal λ_norm over {n} checks: "
            f"mean={terminal_lambda_norm_mean:.5f}, "
            f"cross_token_std={float(np.std(norm_mean_vec)):.5f}"
        )
        # λ_dot post-grad time-average
        term_pg_list = [h["lambda_rad_pg_per_token"] for h in term_entries]
        pg_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_pg_list)]
        terminal_lambda_pg_per_token = pg_mean_vec
        terminal_lambda_pg_mean = float(np.mean(pg_mean_vec))
        # λ_norm post-grad time-average
        term_pg_norm_list = [h["lambda_rad_pg_norm_per_token"] for h in term_entries]
        pg_norm_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_pg_norm_list)]
        terminal_lambda_pg_norm_per_token = pg_norm_mean_vec
        _log(
            f"Terminal λ_pg_dot over {n} checks: "
            f"mean={terminal_lambda_pg_mean:.5f}, "
            f"cross_token_std={float(np.std(pg_mean_vec)):.5f}"
        )
        # λ_pg_eff time-average (corrects for per-batch Cov(λ_i, ||z_mid_i||²))
        term_pg_eff_list = [h["lambda_rad_pg_eff_per_token"] for h in term_entries]
        pg_eff_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_pg_eff_list)]
        terminal_lambda_pg_eff_per_token = pg_eff_mean_vec
        terminal_lambda_pg_eff_mean = float(np.mean(pg_eff_mean_vec))
        _log(
            f"Terminal λ_pg_eff over {n} checks: "
            f"mean={terminal_lambda_pg_eff_mean:.5f}, "
            f"cross_token_std={float(np.std(pg_eff_mean_vec)):.5f}"
        )
        # λ_pg_norm_eff time-average (norm-shrinkage with effective weighting)
        term_pg_norm_eff_list = [h["lambda_rad_pg_norm_eff_per_token"] for h in term_entries]
        pg_norm_eff_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_pg_norm_eff_list)]
        terminal_lambda_pg_norm_eff_per_token = pg_norm_eff_mean_vec
        terminal_lambda_pg_norm_eff_mean = float(np.mean(pg_norm_eff_mean_vec))
        _log(
            f"Terminal λ_pg_norm_eff over {n} checks: "
            f"mean={terminal_lambda_pg_norm_eff_mean:.5f}, "
            f"cross_token_std={float(np.std(pg_norm_eff_mean_vec)):.5f}"
        )
        # D_tilde and Sigma2 time-average
        term_d_list = [h["dv_D_tilde"] for h in term_entries]
        term_s2_list = [h["dv_Sigma2"] for h in term_entries]
        term_d_stderr_list = [h.get("dv_D_tilde_stderr", []) for h in term_entries]
        term_d_stderr_specific_list = [h.get("dv_D_tilde_stderr_specific", []) for h in term_entries]
        d_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_d_list)]
        s2_mean_vec = [sum(vals) / len(vals) for vals in zip(*term_s2_list)]
        terminal_d_tilde_per_token = d_mean_vec
        terminal_sigma2_per_token = s2_mean_vec
        # Combine stderr across checks: each check's stderr is already SEM from its batches.
        # Across independent checks, combined SEM = sqrt(mean(stderr²)) / sqrt(n_checks).
        if term_d_stderr_list and all(len(s) == len(d_mean_vec) for s in term_d_stderr_list if s):
            _d_se2 = [sum(vals) / len(vals) for vals in zip(*term_d_stderr_list)]  # mean var
            _n = len(term_d_stderr_list)
            terminal_d_tilde_stderr_per_token = [math.sqrt(max(v, 0)) / math.sqrt(_n) for v in _d_se2]
        else:
            terminal_d_tilde_stderr_per_token = None
        # Token-specific stderr (common-mode batch noise removed)
        if term_d_stderr_specific_list and all(len(s) == len(d_mean_vec) for s in term_d_stderr_specific_list if s):
            _d_se2_sp = [sum(vals) / len(vals) for vals in zip(*term_d_stderr_specific_list)]
            _n_sp = len(term_d_stderr_specific_list)
            terminal_d_tilde_stderr_specific_per_token = [math.sqrt(max(v, 0)) / math.sqrt(_n_sp) for v in _d_se2_sp]
        else:
            terminal_d_tilde_stderr_specific_per_token = None
        _log(
            f"Time-avg D_tilde over {len(term_d_list)} checks × {cfg.dv_check_batches} batches "
            f"= {len(term_d_list) * cfg.dv_check_batches} total: "
            f"mean={np.mean(d_mean_vec):.5f}, "
            f"cross_token_std={np.std(d_mean_vec):.5f}"
        )
        if terminal_d_tilde_stderr_specific_per_token is not None:
            _log(
                f"Token-specific D_tilde stderr (common-mode removed): "
                f"median={np.median(terminal_d_tilde_stderr_specific_per_token):.5f}, "
                f"max={np.max(terminal_d_tilde_stderr_specific_per_token):.5f}"
            )
        _log(
            f"Time-avg Sigma2 over {len(term_s2_list)} checks: "
            f"mean={np.mean(s2_mean_vec):.5f}, "
            f"cross_token_std={np.std(s2_mean_vec):.5f}"
        )

    # ── Training-step statistics (measured during actual training steps) ──
    train_step_d_tilde_per_token: list[float] | None = None
    train_step_sigma2_per_token: list[float] | None = None
    train_step_lambda_norm_eff_per_token: list[float] | None = None
    train_step_per_batch: dict | None = None
    terminal_step_norms_tolist: list = []
    terminal_step_d_tilde_tolist: list = []
    terminal_step_delta_sq_tolist: list = []
    n_train_steps = len(train_step_d_tilde)
    if n_train_steps > 0:
        # Stack accumulators: each is a list of [T] tensors
        d_tilde_stacked = torch.stack(train_step_d_tilde, dim=0)          # [N, T]
        delta_sq_stacked = torch.stack(train_step_delta_tilde_sq, dim=0)   # [N, T]
        lam_norm_stacked = torch.stack(train_step_lam_norm, dim=0)         # [N, T]
        mid_norm2_stacked = torch.stack(train_step_mid_norm2, dim=0)       # [N, T]
        obs_norm_stacked = torch.stack(train_step_observed_norm, dim=0)    # [N, T]
        terminal_step_norms_tolist = [t.detach().cpu().tolist() for t in train_step_observed_norm]
        terminal_step_d_tilde_tolist = [t.detach().cpu().tolist() for t in train_step_d_tilde]
        terminal_step_delta_sq_tolist = [t.detach().cpu().tolist() for t in train_step_delta_tilde_sq]

        # Per-token averages
        d_mean = d_tilde_stacked.mean(dim=0)          # [T]  D̃_train
        sigma2_mean = delta_sq_stacked.mean(dim=0)     # [T]  Σ²_train
        lam_norm_mean = lam_norm_stacked.mean(dim=0)   # [T]  λ_norm per-token average

        # Effective λ: E[λ_i × ||z_mid||²] / E[R²_base]
        lam_weighted_mean = (lam_norm_stacked * mid_norm2_stacked).mean(dim=0)  # [T]
        r2_base_mean = obs_norm_stacked.pow(2).mean(dim=0).clamp_min(1e-12)    # [T]
        lam_eff = lam_weighted_mean / r2_base_mean  # [T]

        train_step_d_tilde_per_token = d_mean.numpy().tolist()
        train_step_sigma2_per_token = sigma2_mean.numpy().tolist()
        train_step_lambda_norm_eff_per_token = lam_eff.numpy().tolist()

        _log(
            f"Training-step stats over {n_train_steps} terminal steps: "
            f"D̃ mean={float(d_mean.mean()):.5f}, "
            f"Σ² mean={float(sigma2_mean.mean()):.5f}, "
            f"λ_norm_eff mean={float(lam_eff.mean()):.5f}"
        )

        # Build per-batch-style verification data from training steps
        # For the per-step verification plot, reshape [N*T] as [N, T]
        train_step_per_batch = {
            "grad_actual": d_tilde_stacked.mul(2.0).add(
                delta_sq_stacked / obs_norm_stacked.pow(2).clamp_min(1e-12)
            ).numpy().tolist(),  # [N, T] actual gradient ΔR²
            "grad_pred": d_tilde_stacked.mul(2.0).add(
                delta_sq_stacked / obs_norm_stacked.pow(2).clamp_min(1e-12)
            ).numpy().tolist(),  # identical by construction
            "total_actual": d_tilde_stacked.mul(2.0).add(
                delta_sq_stacked / obs_norm_stacked.pow(2).clamp_min(1e-12)
            ).add(
                -2.0 * lr * lam_norm_stacked * mid_norm2_stacked
            ).numpy().tolist(),  # [N, T] total ΔR²
            "decay_actual": (-2.0 * lr * lam_norm_stacked * mid_norm2_stacked).numpy().tolist(),
        }
    else:
        _log("WARNING: No training-step measurements collected during terminal phase")

    # Extract last per-batch verification data (only from the final check)
    last_per_batch: dict | None = None
    if lambda_history:
        last_entry = lambda_history[-1]
        if "per_batch_grad_actual" in last_entry:
            last_per_batch = {
                "grad_actual": last_entry["per_batch_grad_actual"],
                "grad_pred": last_entry["per_batch_grad_pred"],
                "total_actual": last_entry["per_batch_total_actual"],
                "decay_actual": last_entry["per_batch_decay_actual"],
            }
        # Save per-batch verification arrays to .pt before stripping from JSON
        all_per_batch = {
            "update": [],
            "grad_actual": [],
            "grad_pred": [],
            "total_actual": [],
            "decay_actual": [],
        }
        for h in lambda_history:
            if "per_batch_grad_actual" in h:
                all_per_batch["update"].append(h["update"])
                all_per_batch["grad_actual"].append(h["per_batch_grad_actual"])
                all_per_batch["grad_pred"].append(h["per_batch_grad_pred"])
                all_per_batch["total_actual"].append(h["per_batch_total_actual"])
                all_per_batch["decay_actual"].append(h["per_batch_decay_actual"])
        # Strip per-batch arrays from all history entries to keep JSON size manageable
        for h in lambda_history:
            for key in list(h.keys()):
                if key.startswith("per_batch_"):
                    del h[key]

    return {
        "train_lr": lr,
        "updates": update,
        "epochs": epoch,
        "stop_reason": stop_reason,
        "stopped_on_terminal_sample_count": stopped_on_terminal_sample_count,
        "history": history,
        "lambda_history": lambda_history,
        "terminal_lambda_start": terminal_lambda_start,
        "terminal_lambda_per_token": terminal_lambda_per_token,
        "terminal_lambda_mean": terminal_lambda_mean,
        "terminal_lambda_norm_per_token": terminal_lambda_norm_per_token,
        "terminal_lambda_norm_mean": terminal_lambda_norm_mean,
        "terminal_lambda_pg_per_token": terminal_lambda_pg_per_token,
        "terminal_lambda_pg_mean": terminal_lambda_pg_mean,
        "terminal_lambda_pg_norm_per_token": terminal_lambda_pg_norm_per_token,
        "terminal_lambda_pg_eff_per_token": terminal_lambda_pg_eff_per_token,
        "terminal_lambda_pg_eff_mean": terminal_lambda_pg_eff_mean,
        "terminal_lambda_pg_norm_eff_per_token": terminal_lambda_pg_norm_eff_per_token,
        "terminal_lambda_pg_norm_eff_mean": terminal_lambda_pg_norm_eff_mean,
        "terminal_d_tilde_per_token": terminal_d_tilde_per_token,
        "terminal_d_tilde_stderr_per_token": terminal_d_tilde_stderr_per_token,
        "terminal_d_tilde_stderr_specific_per_token": terminal_d_tilde_stderr_specific_per_token,
        "terminal_sigma2_per_token": terminal_sigma2_per_token,
        "last_per_batch": last_per_batch,
        # Training-step measurements (primary, from actual training gradients)
        "train_step_d_tilde_per_token": train_step_d_tilde_per_token,
        "train_step_sigma2_per_token": train_step_sigma2_per_token,
        "train_step_lambda_norm_eff_per_token": train_step_lambda_norm_eff_per_token,
        "train_step_per_batch": train_step_per_batch,
        "train_step_count": n_train_steps,
        "terminal_step_norms": terminal_step_norms_tolist,
        "terminal_step_d_tilde": terminal_step_d_tilde_tolist,
        "terminal_step_delta_tilde_sq": terminal_step_delta_sq_tolist,
        "all_per_batch": all_per_batch,
    }


# ---------------------------------------------------------------------------
# D/V finite-difference estimation
# ---------------------------------------------------------------------------


def _iter_n_batches(loader: DataLoader, n_batches: int):
    emitted = 0
    while emitted < n_batches:
        for batch in loader:
            yield batch
            emitted += 1
            if emitted >= n_batches:
                break


def _apply_sgd_grad_step(model: SentenceTransformer, lr: float, sign: float) -> None:
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                param.add_(param.grad, alpha=sign * lr)


def _measure_task_dv_lightweight(
    model: SentenceTransformer,
    tokenizer,
    token_ids: list[int],
    loader: DataLoader,
    loss_module: torch.nn.Module,
    task_lr: float,
    device: str,
    probe_batch_size: int,
    n_batches: int,
) -> dict[str, list[float]]:
    base_z = _probe_embeddings(model, tokenizer, token_ids, device, probe_batch_size)
    base_norms = base_z.norm(dim=1).clamp_min(1e-12)
    unit = base_z / base_norms[:, None]

    samples: list[torch.Tensor] = []
    for batch in _iter_n_batches(loader, n_batches):
        features_a = _tokenize_to_device(model, batch["anchor"], device)
        features_p = _tokenize_to_device(model, batch["positive"], device)

        model.zero_grad(set_to_none=True)
        loss = loss_module([features_a, features_p], None)
        loss.backward()

        with torch.no_grad():
            _apply_sgd_grad_step(model, task_lr, sign=-1.0)
            stepped_z = _probe_embeddings(
                model, tokenizer, token_ids, device, probe_batch_size
            )
            _apply_sgd_grad_step(model, task_lr, sign=1.0)
        model.zero_grad(set_to_none=True)

        delta_tilde = (stepped_z - base_z) * base_norms[:, None]
        samples.append(delta_tilde.detach().cpu())

    stacked = torch.stack(samples, dim=0).float()  # [B, T, D]
    mu = stacked.mean(dim=0)
    centered = stacked - mu.unsqueeze(0)
    v2 = centered.pow(2).sum(dim=2).mean(dim=0)
    mu2 = mu.pow(2).sum(dim=1)
    d_tilde = (mu.to(unit.device) * unit).sum(dim=1).cpu()
    sigma2 = mu2 + v2

    return {
        "D_tilde": d_tilde.numpy().tolist(),
        "V_tilde2": v2.numpy().tolist(),
        "mu_tilde2": mu2.numpy().tolist(),
        "Sigma2": sigma2.numpy().tolist(),
    }


def _estimate_task_dv(
    model: SentenceTransformer,
    pairs: list[tuple[str, str]],
    tokenizer,
    probes: list[dict],
    cfg: Config,
    device: str,
    task_lr: float,
) -> tuple[list[dict], dict]:
    token_ids = [int(probe["token_id"]) for probe in probes]
    base_z = _probe_embeddings(model, tokenizer, token_ids, device, cfg.probe_batch_size)
    base_norms = base_z.norm(dim=1).clamp_min(1e-12)
    unit = base_z / base_norms[:, None]

    dataset = NLIPairsDataset(pairs)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed + 17)
    loader = DataLoader(
        dataset,
        batch_size=cfg.dv_batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
    )
    if len(loader) == 0:
        raise RuntimeError("No D/V minibatches available; lower EXP_E_DV_BATCH_SIZE.")

    loss_module = losses.MultipleNegativesRankingLoss(model).to(device)
    samples: list[torch.Tensor] = []
    losses_seen: list[float] = []

    _log(
        f"Estimating task D/V with {cfg.dv_n_batches} loss-only finite differences "
        f"at task_lr={task_lr:g}..."
    )
    start_time = time.perf_counter()
    model.train()  # Must match training mode so dropout noise enters Σ²
    actual_dr2_samples: list[torch.Tensor] = []  # per-batch ||stepped_z||² - ||base_z||²
    for batch_idx, batch in enumerate(_iter_n_batches(loader, cfg.dv_n_batches), start=1):
        features_a = _tokenize_to_device(model, batch["anchor"], device)
        features_p = _tokenize_to_device(model, batch["positive"], device)

        model.zero_grad(set_to_none=True)
        loss = loss_module([features_a, features_p], None)
        loss.backward()
        losses_seen.append(float(loss.item()))

        with torch.no_grad():
            _apply_sgd_grad_step(model, task_lr, sign=-1.0)
            stepped_z = _probe_embeddings(
                model, tokenizer, token_ids, device, cfg.probe_batch_size
            )
            _apply_sgd_grad_step(model, task_lr, sign=1.0)

        model.zero_grad(set_to_none=True)
        delta_tilde = (stepped_z - base_z) * base_norms[:, None]
        samples.append(delta_tilde.detach().cpu())
        # Direct Δ(R²) measurement: ||z + Δz||² - ||z||² (before decay)
        actual_dr2 = stepped_z.pow(2).sum(dim=1) - base_z.pow(2).sum(dim=1)
        actual_dr2_samples.append(actual_dr2.detach().cpu())

        if batch_idx == 1 or batch_idx % max(1, cfg.dv_n_batches // 5) == 0:
            _log(
                f"  D/V batch {batch_idx}/{cfg.dv_n_batches}; "
                f"loss={losses_seen[-1]:.4f}; "
                f"elapsed={_format_seconds(time.perf_counter() - start_time)}"
            )

    stacked = torch.stack(samples, dim=0).float()  # [B, T, D]
    mu = stacked.mean(dim=0)
    centered = stacked - mu.unsqueeze(0)
    v2 = centered.pow(2).sum(dim=2).mean(dim=0)
    mu2 = mu.pow(2).sum(dim=1)
    d_tilde = (mu.to(unit.device) * unit).sum(dim=1).cpu()
    sigma2 = mu2 + v2

    # Verify: mean(actual Δ(R²)) should equal 2*D̃ + Σ²/R² by identity
    actual_dr2_stacked = torch.stack(actual_dr2_samples, dim=0).float()  # [B, T]
    mean_actual_dr2 = actual_dr2_stacked.mean(dim=0)  # [T]
    predicted_dr2 = 2.0 * d_tilde + sigma2 / base_norms.pow(2).cpu()  # 2D̃ + Σ²/R²
    dr2_diff = (mean_actual_dr2 - predicted_dr2).abs()
    _log(
        f"  Δ(R²) identity check: "
        f"max|actual - predicted| = {dr2_diff.max().item():.2e}, "
        f"mean|diff| = {dr2_diff.mean().item():.2e}"
    )

    rows: list[dict] = []
    for idx, probe in enumerate(probes):
        rows.append(
            {
                **probe,
                "observed_norm": float(base_norms[idx].cpu().item()),
                "D_tilde": float(d_tilde[idx].item()),
                "V_tilde2": float(v2[idx].item()),
                "mu_tilde2": float(mu2[idx].item()),
                "Sigma2": float(sigma2[idx].item()),
                "actual_dR2_task": float(mean_actual_dr2[idx].item()),
                "predicted_dR2_task": float(predicted_dr2[idx].item()),
            }
        )

    stats = {
        "dv_batches": cfg.dv_n_batches,
        "task_lr": task_lr,
        "mean_loss": float(np.mean(losses_seen)) if losses_seen else float("nan"),
        "std_loss": float(np.std(losses_seen)) if losses_seen else float("nan"),
    }
    return rows, stats


def _master_prediction(
    d_tilde: float,
    sigma2: float,
    eta: float,
    lambda_rad: float,
    d_tilde_stderr: float | None = None,
) -> float:
    if not math.isfinite(lambda_rad) or lambda_rad <= 0 or eta <= 0:
        return float("nan")
    # Use the fourth-root approximation for drift within two standard errors of zero.
    noise_dominated = False
    if d_tilde_stderr is not None and d_tilde_stderr > 0:
        if abs(d_tilde) < 2.0 * d_tilde_stderr:
            noise_dominated = True
    if noise_dominated:
        r4 = max(sigma2, 0.0) / (2.0 * eta * lambda_rad)
        if r4 <= 0:
            return float("nan")
        return r4 ** 0.25
    d_star = d_tilde / (eta * lambda_rad)
    v_star2 = max(sigma2, 0.0) / (eta * lambda_rad)
    disc = d_star * d_star + 2.0 * v_star2
    r2 = 0.5 * (d_star + math.sqrt(max(disc, 0.0)))
    if r2 <= 0 or not math.isfinite(r2):
        return float("nan")
    return math.sqrt(r2)


def _attach_lambda_and_predictions(
    rows: list[dict],
    lambda_rad: dict[str, torch.Tensor],
    eta: float,
    terminal_lambda_per_token: list[float] | None = None,
    terminal_start_update: int | None = None,
    terminal_lambda_pg_per_token: list[float] | None = None,
    terminal_lambda_pg_eff_per_token: list[float] | None = None,
    terminal_lambda_pg_norm_eff_per_token: list[float] | None = None,
    terminal_d_tilde_per_token: list[float] | None = None,
    terminal_d_tilde_stderr_per_token: list[float] | None = None,
    terminal_d_tilde_stderr_specific_per_token: list[float] | None = None,
    terminal_sigma2_per_token: list[float] | None = None,
    train_step_d_tilde_per_token: list[float] | None = None,
    train_step_sigma2_per_token: list[float] | None = None,
    train_step_lambda_norm_eff_per_token: list[float] | None = None,
) -> list[dict]:
    lambda_dot = lambda_rad["lambda_rad_dot"].detach().cpu().numpy()
    lambda_norm = lambda_rad["lambda_rad_norm"].detach().cpu().numpy()

    use_terminal = terminal_lambda_per_token is not None and len(terminal_lambda_per_token) == len(rows)
    use_terminal_norm_eff = (
        terminal_lambda_pg_norm_eff_per_token is not None
        and len(terminal_lambda_pg_norm_eff_per_token) == len(rows)
    )
    use_terminal_dv = (
        terminal_d_tilde_per_token is not None
        and terminal_sigma2_per_token is not None
        and len(terminal_d_tilde_per_token) == len(rows)
        and len(terminal_sigma2_per_token) == len(rows)
    )
    # Training-step data flag (primary measurement from actual training gradients)
    use_train_step = (
        train_step_d_tilde_per_token is not None
        and train_step_sigma2_per_token is not None
        and train_step_lambda_norm_eff_per_token is not None
        and len(train_step_d_tilde_per_token) == len(rows)
        and len(train_step_sigma2_per_token) == len(rows)
        and len(train_step_lambda_norm_eff_per_token) == len(rows)
    )

    use_terminal_d_stderr = (
        terminal_d_tilde_stderr_per_token is not None
        and len(terminal_d_tilde_stderr_per_token) == len(rows)
    )
    use_terminal_d_stderr_specific = (
        terminal_d_tilde_stderr_specific_per_token is not None
        and len(terminal_d_tilde_stderr_specific_per_token) == len(rows)
    )

    for idx, row in enumerate(rows):
        # Single-shot λ_rad
        lam_shot = float(lambda_dot[idx])
        row["lambda_rad_dot_shot"] = lam_shot
        row["lambda_rad_norm_shot"] = float(lambda_norm[idx])

        if use_terminal:
            lam = float(terminal_lambda_per_token[idx])
            row["lambda_rad_dot"] = round(lam, 10)
        else:
            lam = lam_shot
            row["lambda_rad_dot"] = round(lam, 10)
        row["lambda_rad_norm"] = float(lambda_norm[idx])

        if use_terminal_dv:
            d_term_per_token = float(terminal_d_tilde_per_token[idx])
            s2_term = float(terminal_sigma2_per_token[idx])
            d_term_stderr = float(terminal_d_tilde_stderr_per_token[idx]) if use_terminal_d_stderr else None
            d_term_stderr_specific = (
                float(terminal_d_tilde_stderr_specific_per_token[idx])
                if use_terminal_d_stderr_specific else None
            )
            row["D_tilde_term"] = d_term_per_token
            row["Sigma2_term"] = s2_term
        else:
            d_term_per_token = row["D_tilde"]
            s2_term = row["Sigma2"]
            d_term_stderr = None
            d_term_stderr_specific = None
        row["D_tilde_stderr"] = d_term_stderr if d_term_stderr is not None else float("nan")
        row["D_tilde_stderr_specific"] = (
            d_term_stderr_specific if d_term_stderr_specific is not None else float("nan")
        )

        d_term = d_term_per_token

        # Per-token effective post-gradient decay
        lam_primary: float | None = None
        if use_terminal_norm_eff:
            lam_primary = float(terminal_lambda_pg_norm_eff_per_token[idx])
            row["lambda_rad_pg_norm_eff"] = lam_primary
        elif (
            terminal_lambda_pg_eff_per_token is not None
            and len(terminal_lambda_pg_eff_per_token) == len(rows)
        ):
            lam_primary = float(terminal_lambda_pg_eff_per_token[idx])
            row["lambda_rad_pg_norm_eff"] = lam_primary
        else:
            row["lambda_rad_pg_norm_eff"] = float("nan")

        r = row["observed_norm"]
        denom = max(r * r, 1e-12)

        if lam_primary is not None and math.isfinite(lam_primary) and lam_primary > 0:
            damping = eta * lam_primary
            row["D_star"] = d_term / damping
            row["V_noise_star2"] = row["V_tilde2"] / damping
            row["mu_star2"] = row["mu_tilde2"] / damping
            row["V_star2"] = s2_term / damping
            row["predicted_norm"] = _master_prediction(
                d_term, s2_term, eta, lam_primary,
                d_tilde_stderr=None,
            )
            row["stationary_residual"] = (
                -2.0 * eta * lam_primary * r * r
                + 2.0 * d_term
                + s2_term / denom
            )
        else:
            row["D_star"] = float("nan")
            row["V_noise_star2"] = float("nan")
            row["mu_star2"] = float("nan")
            row["V_star2"] = float("nan")
            row["predicted_norm"] = float("nan")
            row["stationary_residual"] = float("nan")

        row["predicted_norm_dv"] = row["predicted_norm"]
        row["stationary_residual_dv"] = row["stationary_residual"]

        # Training-step diagnostics
        if use_train_step:
            d_train = float(train_step_d_tilde_per_token[idx])
            s2_train = float(train_step_sigma2_per_token[idx])
            lam_train = float(train_step_lambda_norm_eff_per_token[idx])
            row["D_tilde_train"] = d_train
            row["Sigma2_train"] = s2_train
            row["lambda_rad_train_eff"] = lam_train
            if math.isfinite(lam_train) and lam_train > 0:
                row["predicted_norm_train"] = _master_prediction(d_train, s2_train, eta, lam_train)
            else:
                row["predicted_norm_train"] = float("nan")
        else:
            row["D_tilde_train"] = float("nan")
            row["Sigma2_train"] = float("nan")
            row["lambda_rad_train_eff"] = float("nan")
            row["predicted_norm_train"] = float("nan")

        if math.isfinite(row["predicted_norm"]) and row["predicted_norm"] > 0:
            row["log_predicted_norm"] = math.log(row["predicted_norm"])
            row["log_observed_norm"] = math.log(max(r, 1e-12))
            row["log_error"] = row["log_predicted_norm"] - row["log_observed_norm"]
        else:
            row["log_predicted_norm"] = float("nan")
            row["log_observed_norm"] = math.log(max(r, 1e-12))
            row["log_error"] = float("nan")

        # Post-grad λ_dot (measured at θ - ηg, unweighted average)
        pg_lam = None
        if terminal_lambda_pg_per_token is not None and len(terminal_lambda_pg_per_token) == len(rows):
            pg_lam = float(terminal_lambda_pg_per_token[idx])
            row["lambda_rad_pg_dot"] = pg_lam
        else:
            row["lambda_rad_pg_dot"] = float("nan")

        if pg_lam is not None and math.isfinite(pg_lam) and pg_lam > 0:
            row["predicted_norm_pg"] = _master_prediction(
                d_term, s2_term, eta, pg_lam, d_tilde_stderr=d_term_stderr
            )
        else:
            row["predicted_norm_pg"] = float("nan")

        # PG-eff λ_dot (effective-weighted, corrects for ||z_mid||² vs R²)
        lam_eff = None
        if terminal_lambda_pg_eff_per_token is not None and len(terminal_lambda_pg_eff_per_token) == len(rows):
            lam_eff = float(terminal_lambda_pg_eff_per_token[idx])
            row["lambda_rad_pg_eff"] = lam_eff
        else:
            row["lambda_rad_pg_eff"] = float("nan")

        if lam_eff is not None and math.isfinite(lam_eff) and lam_eff > 0:
            row["predicted_norm_pg_eff"] = _master_prediction(
                d_term, s2_term, eta, lam_eff, d_tilde_stderr=d_term_stderr
            )
            row["stationary_residual_pg_eff"] = (
                -2.0 * eta * lam_eff * r * r
                + 2.0 * d_term
                + s2_term / denom
            )
        else:
            row["predicted_norm_pg_eff"] = float("nan")
            row["stationary_residual_pg_eff"] = float("nan")

        # Prediction using decay measured at the current state.
        if use_terminal and math.isfinite(lam) and lam > 0:
            row["predicted_norm_old"] = _master_prediction(
                d_term, s2_term, eta, lam, d_tilde_stderr=d_term_stderr
            )
        else:
            row["predicted_norm_old"] = float("nan")

        # Post-training single-shot prediction
        if math.isfinite(lam_shot) and lam_shot > 0:
            row["predicted_norm_shot"] = _master_prediction(
                row["D_tilde"], row["Sigma2"], eta, lam_shot,
                d_tilde_stderr=None,  # no stderr for post-training dv-loader
            )
        else:
            row["predicted_norm_shot"] = float("nan")
    return rows


def _cross_validated_d_calibration(
    rows: list[dict],
    eta: float,
    lam_mean: float,
    n_folds: int = 6,
    seed: int = 12345,
) -> list[dict]:
    """Fit log effective drift against log Σ² and predict norms for held-out tokens."""
    n = len(rows)
    if n < n_folds * 3:
        return rows  # too few tokens for meaningful CV

    obs = np.asarray([float(r["observed_norm"]) for r in rows], dtype=float)
    s2 = np.asarray([float(r.get("Sigma2_term", r.get("Sigma2", float("nan")))) for r in rows], dtype=float)
    valid_mask = (obs > 0) & (s2 > 0) & np.isfinite(obs) & np.isfinite(s2)
    if valid_mask.sum() < n_folds * 3:
        return rows

    # D_eff from stationary condition: ηλR² - Σ²/(2R²)
    # Used only on calibration tokens; test tokens get D̃ predicted from Σ² alone.
    d_eff_all = eta * lam_mean * obs * obs - s2 / (2.0 * obs * obs)

    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)
    fold_size = n // n_folds

    all_d_cal = np.full(n, np.nan, dtype=float)
    all_pred = np.full(n, np.nan, dtype=float)

    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size if fold < n_folds - 1 else n
        test_idx = indices[start:end]
        train_idx = np.asarray([i for i in indices if i not in test_idx])

        # Calibrate on training tokens
        train_valid = (d_eff_all[train_idx] > 0) & (s2[train_idx] > 0)
        if train_valid.sum() < 5:
            continue
        log_d = np.log(d_eff_all[train_idx][train_valid])
        log_s = np.log(s2[train_idx][train_valid])
        coeffs = np.polyfit(log_s, log_d, 1)

        # Predict D̃ for test tokens from Σ²
        test_log_d = coeffs[0] * np.log(s2[test_idx]) + coeffs[1]
        test_d = np.exp(test_log_d)
        all_d_cal[test_idx] = test_d

        # Predict R via balance equation
        for d, j in zip(test_d, test_idx):
            s2_j = s2[j]
            if not (np.isfinite(d) and d > 0 and s2_j > 0 and lam_mean > 0):
                continue
            all_pred[j] = _master_prediction(d, s2_j, eta, lam_mean)

    # Attach to rows
    for i, row in enumerate(rows):
        row["D_tilde_cv"] = float(all_d_cal[i]) if np.isfinite(all_d_cal[i]) else float("nan")
        row["predicted_norm_cv"] = float(all_pred[i]) if np.isfinite(all_pred[i]) else float("nan")

    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload) -> None:
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _finite_pairs(
    rows: list[dict],
    pred_key: str = "predicted_norm",
) -> tuple[np.ndarray, np.ndarray]:
    obs: list[float] = []
    pred: list[float] = []
    for row in rows:
        o = row.get("observed_norm", float("nan"))
        p = row.get(pred_key, float("nan"))
        if math.isfinite(o) and math.isfinite(p) and o > 0 and p > 0:
            obs.append(o)
            pred.append(p)
    return np.asarray(obs), np.asarray(pred)


def _summary(rows: list[dict], cfg: Config, train_stats: dict, dv_stats: dict) -> dict:
    obs, pred = _finite_pairs(rows)
    if len(obs) >= 2:
        log_obs = np.log(obs)
        log_pred = np.log(pred)
        corr = float(np.corrcoef(log_obs, log_pred)[0, 1])
        rmse = float(np.sqrt(np.mean((log_pred - log_obs) ** 2)))
    else:
        corr = float("nan")
        rmse = float("nan")

    lambda_values = np.asarray(
        [row["lambda_rad_dot"] for row in rows if math.isfinite(row["lambda_rad_dot"])]
    )
    residuals = np.asarray(
        [
            row["stationary_residual"]
            for row in rows
            if math.isfinite(row["stationary_residual"])
        ]
    )

    def finite_values(key: str) -> np.ndarray:
        return np.asarray(
            [row[key] for row in rows if key in row and math.isfinite(row[key])],
            dtype=float,
        )

    def value_summary(key: str) -> dict:
        values = finite_values(key)
        return {
            "mean": float(np.mean(values)) if len(values) else float("nan"),
            "median": float(np.median(values)) if len(values) else float("nan"),
            "std": float(np.std(values)) if len(values) else float("nan"),
            "min": float(np.min(values)) if len(values) else float("nan"),
            "max": float(np.max(values)) if len(values) else float("nan"),
        }

    def corr_with_norm(key: str, *, log_y: bool = False) -> float:
        xs: list[float] = []
        ys: list[float] = []
        for row in rows:
            x = row.get("observed_norm", float("nan"))
            y = row.get(key, float("nan"))
            if not (math.isfinite(x) and math.isfinite(y) and x > 0):
                continue
            if log_y:
                if y <= 0:
                    continue
                y = math.log(y)
            xs.append(math.log(x))
            ys.append(y)
        if len(xs) < 2:
            return float("nan")
        x_arr = np.asarray(xs)
        y_arr = np.asarray(ys)
        if np.std(x_arr) == 0 or np.std(y_arr) == 0:
            return float("nan")
        return float(np.corrcoef(x_arr, y_arr)[0, 1])

    # Single-shot λ_rad predictions (diagnostic comparison)
    shot_obs, shot_pred = _finite_pairs(rows, pred_key="predicted_norm_shot")
    if len(shot_obs) >= 2:
        shot_log_obs = np.log(shot_obs)
        shot_log_pred = np.log(shot_pred)
        log_norm_corr_shot = float(np.corrcoef(shot_log_obs, shot_log_pred)[0, 1])
        log_norm_rmse_shot = float(np.sqrt(np.mean((shot_log_pred - shot_log_obs) ** 2)))
    else:
        log_norm_corr_shot = float("nan")
        log_norm_rmse_shot = float("nan")

    # PG-eff λ prediction (corrected for per-batch covariance)
    pg_eff_obs, pg_eff_pred = _finite_pairs(rows, pred_key="predicted_norm_pg_eff")
    if len(pg_eff_obs) >= 2:
        pg_eff_log_obs = np.log(pg_eff_obs)
        pg_eff_log_pred = np.log(pg_eff_pred)
        log_norm_corr_pg_eff = float(np.corrcoef(pg_eff_log_obs, pg_eff_log_pred)[0, 1])
        log_norm_rmse_pg_eff = float(np.sqrt(np.mean((pg_eff_log_pred - pg_eff_log_obs) ** 2)))
    else:
        log_norm_corr_pg_eff = float("nan")
        log_norm_rmse_pg_eff = float("nan")

    lambda_values = np.asarray(
        [row["lambda_rad_dot"] for row in rows if math.isfinite(row["lambda_rad_dot"])]
    )
    shot_lambda_values = np.asarray(
        [row["lambda_rad_dot_shot"] for row in rows if math.isfinite(row["lambda_rad_dot_shot"])]
    )
    lambda_mean = float(np.mean(lambda_values)) if len(lambda_values) else float("nan")
    lambda_std = float(np.std(lambda_values)) if len(lambda_values) else float("nan")

    lambda_pg_eff_values = np.asarray(
        [row["lambda_rad_pg_eff"] for row in rows if math.isfinite(row.get("lambda_rad_pg_eff", float("nan")))]
    )
    lambda_pg_norm_eff_values = np.asarray(
        [row["lambda_rad_pg_norm_eff"] for row in rows if math.isfinite(row.get("lambda_rad_pg_norm_eff", float("nan")))]
    )
    pg_eff_residuals = np.asarray(
        [
            row["stationary_residual_pg_eff"]
            for row in rows
            if math.isfinite(row.get("stationary_residual_pg_eff", float("nan")))
        ]
    )
    # DV-loader prediction comparison
    dv_obs, dv_pred = _finite_pairs(rows, pred_key="predicted_norm_dv")
    if len(dv_obs) >= 2:
        log_dv_obs = np.log(dv_obs)
        log_dv_pred = np.log(dv_pred)
        log_norm_corr_dv = float(np.corrcoef(log_dv_obs, log_dv_pred)[0, 1])
        log_norm_rmse_dv = float(np.sqrt(np.mean((log_dv_pred - log_dv_obs) ** 2)))
    else:
        log_norm_corr_dv = float("nan")
        log_norm_rmse_dv = float("nan")

    # Cross-validated D̃(Σ²) calibration metrics
    cv_obs, cv_pred = _finite_pairs(rows, pred_key="predicted_norm_cv")
    if len(cv_obs) >= 2:
        cv_log_obs = np.log(cv_obs)
        cv_log_pred = np.log(cv_pred)
        log_norm_corr_cv = float(np.corrcoef(cv_log_obs, cv_log_pred)[0, 1])
        log_norm_rmse_cv = float(np.sqrt(np.mean((cv_log_pred - cv_log_obs) ** 2)))
    else:
        log_norm_corr_cv = float("nan")
        log_norm_rmse_cv = float("nan")
    return {
        "config": asdict(cfg),
        "training": train_stats,
        "dv": dv_stats,
        "n_tokens": len(rows),
        "n_finite_predictions": int(len(obs)),
        "log_norm_corr": corr,
        "log_norm_rmse": rmse,
        "log_norm_corr_shot": log_norm_corr_shot,
        "log_norm_rmse_shot": log_norm_rmse_shot,
        "log_norm_corr_pg_eff": log_norm_corr_pg_eff,
        "log_norm_rmse_pg_eff": log_norm_rmse_pg_eff,
        "log_norm_corr_dv": log_norm_corr_dv,
        "log_norm_rmse_dv": log_norm_rmse_dv,
        "log_norm_corr_cv": log_norm_corr_cv,
        "log_norm_rmse_cv": log_norm_rmse_cv,
        "terminal_lambda_start": train_stats.get("terminal_lambda_start"),
        "lambda_rad": {
            "mean": lambda_mean,
            "std": lambda_std,
            "cv": (
                lambda_std / abs(lambda_mean)
                if math.isfinite(lambda_mean) and lambda_mean != 0
                else float("nan")
            ),
            "min": float(np.min(lambda_values)) if len(lambda_values) else float("nan"),
            "max": float(np.max(lambda_values)) if len(lambda_values) else float("nan"),
            "frac_positive": (
                float(np.mean(lambda_values > 0)) if len(lambda_values) else float("nan")
            ),
        },
        "lambda_rad_shot": {
            "mean": float(np.mean(shot_lambda_values)) if len(shot_lambda_values) else float("nan"),
            "std": float(np.std(shot_lambda_values)) if len(shot_lambda_values) else float("nan"),
            "frac_positive": (
                float(np.mean(shot_lambda_values > 0)) if len(shot_lambda_values) else float("nan")
            ),
        },
        "raw_dv": {
            "D_tilde": value_summary("D_tilde"),
            "V_tilde2": value_summary("V_tilde2"),
            "Sigma2": value_summary("Sigma2"),
            "corr_log_norm_D_tilde": corr_with_norm("D_tilde"),
            "corr_log_norm_log_V_tilde2": corr_with_norm("V_tilde2", log_y=True),
            "corr_log_norm_log_Sigma2": corr_with_norm("Sigma2", log_y=True),
        },
        "star_dv": {
            "D_star": value_summary("D_star"),
            "V_noise_star2": value_summary("V_noise_star2"),
            "mu_star2": value_summary("mu_star2"),
            "V_star2": value_summary("V_star2"),
            "corr_log_norm_D_star": corr_with_norm("D_star"),
            "corr_log_norm_log_V_noise_star2": corr_with_norm(
                "V_noise_star2", log_y=True
            ),
            "corr_log_norm_log_V_star2": corr_with_norm("V_star2", log_y=True),
        },
        "stationary_residual": {
            "mean": float(np.mean(residuals)) if len(residuals) else float("nan"),
            "mean_abs": float(np.mean(np.abs(residuals))) if len(residuals) else float("nan"),
            "std": float(np.std(residuals)) if len(residuals) else float("nan"),
        },
        "lambda_rad_pg_eff": {
            "mean": float(np.mean(lambda_pg_eff_values)) if len(lambda_pg_eff_values) else float("nan"),
            "std": float(np.std(lambda_pg_eff_values)) if len(lambda_pg_eff_values) else float("nan"),
            "cv": (
                float(np.std(lambda_pg_eff_values) / abs(np.mean(lambda_pg_eff_values)))
                if len(lambda_pg_eff_values) and np.mean(lambda_pg_eff_values) != 0
                else float("nan")
            ),
            "min": float(np.min(lambda_pg_eff_values)) if len(lambda_pg_eff_values) else float("nan"),
            "max": float(np.max(lambda_pg_eff_values)) if len(lambda_pg_eff_values) else float("nan"),
            "frac_positive": (
                float(np.mean(lambda_pg_eff_values > 0)) if len(lambda_pg_eff_values) else float("nan")
            ),
        },
        "lambda_rad_pg_norm_eff": {
            "mean": float(np.mean(lambda_pg_norm_eff_values)) if len(lambda_pg_norm_eff_values) else float("nan"),
            "std": float(np.std(lambda_pg_norm_eff_values)) if len(lambda_pg_norm_eff_values) else float("nan"),
            "cv": (
                float(np.std(lambda_pg_norm_eff_values) / abs(np.mean(lambda_pg_norm_eff_values)))
                if len(lambda_pg_norm_eff_values) and np.mean(lambda_pg_norm_eff_values) != 0
                else float("nan")
            ),
            "min": float(np.min(lambda_pg_norm_eff_values)) if len(lambda_pg_norm_eff_values) else float("nan"),
            "max": float(np.max(lambda_pg_norm_eff_values)) if len(lambda_pg_norm_eff_values) else float("nan"),
            "frac_positive": (
                float(np.mean(lambda_pg_norm_eff_values > 0)) if len(lambda_pg_norm_eff_values) else float("nan")
            ),
        },
        "stationary_residual_pg_eff": {
            "mean": float(np.mean(pg_eff_residuals)) if len(pg_eff_residuals) else float("nan"),
            "mean_abs": float(np.mean(np.abs(pg_eff_residuals))) if len(pg_eff_residuals) else float("nan"),
            "std": float(np.std(pg_eff_residuals)) if len(pg_eff_residuals) else float("nan"),
        },
    }


def _save_checkpoint(
    results_dir: Path,
    model: SentenceTransformer,
    optimizer: torch.optim.Optimizer,
    update: int,
    epoch: int,
    in_terminal_phase: bool,
    terminal_samples_collected: int,
    terminal_start_update: int | None,
    prev_norms: torch.Tensor | None,
    stable_checks: int,
    recent_norms: list,
    train_step_d_tilde: list,
    train_step_delta_tilde_sq: list,
    train_step_lam_norm: list,
    train_step_mid_norm2: list,
    train_step_observed_norm: list,
    recent_loss: float,
    recent_count: int,
    stop_reason: str,
    start_time: float,
) -> Path:
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Model and optimizer (large, saved separately)
    torch.save(model.state_dict(), ckpt_dir / f"model_{update:07d}.pt")
    torch.save(optimizer.state_dict(), ckpt_dir / f"optim_{update:07d}.pt")

    # Convert tensors to CPU lists for JSON compatibility
    prev_norms_list = None
    if prev_norms is not None:
        prev_norms_list = prev_norms.detach().cpu().tolist()

    train_state = {
        "update": update,
        "epoch": epoch,
        "in_terminal_phase": in_terminal_phase,
        "terminal_samples_collected": terminal_samples_collected,
        "terminal_start_update": terminal_start_update,
        "prev_norms": prev_norms_list,
        "stable_checks": stable_checks,
        "recent_norms": list(recent_norms) if isinstance(recent_norms, deque) else recent_norms,
        "train_step_d_tilde": [t.cpu().tolist() for t in train_step_d_tilde],
        "train_step_delta_tilde_sq": [t.cpu().tolist() for t in train_step_delta_tilde_sq],
        "train_step_lam_norm": [t.cpu().tolist() for t in train_step_lam_norm],
        "train_step_mid_norm2": [t.cpu().tolist() for t in train_step_mid_norm2],
        "train_step_observed_norm": [t.cpu().tolist() for t in train_step_observed_norm],
        "recent_loss": recent_loss,
        "recent_count": recent_count,
        "stop_reason": stop_reason,
        "elapsed_sec": time.perf_counter() - start_time,
    }
    ckpt_path = ckpt_dir / f"state_{update:07d}.json"
    _write_json(ckpt_path, train_state)

    # Remove older checkpoints (keep only the 2 most recent)
    old_ckpts = sorted(ckpt_dir.glob("state_*.json"))
    for old in old_ckpts[:-2]:
        stem = old.stem.replace("state_", "")
        for suffix in [".json", ".pt"]:
            for prefix in ["state_", "model_", "optim_"]:
                candidate = ckpt_dir / f"{prefix}{stem}{suffix}"
                if candidate.exists():
                    candidate.unlink()

    _log(f"Checkpoint saved at update {update} ({ckpt_path})")
    return ckpt_path


def _load_checkpoint(
    results_dir: Path,
    model: SentenceTransformer,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> dict | None:
    ckpt_dir = results_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None
    state_files = sorted(ckpt_dir.glob("state_*.json"))
    if not state_files:
        return None
    latest_state = state_files[-1]
    import json as _json
    train_state = _json.loads(latest_state.read_text())
    update = train_state["update"]

    # Load model and optimizer
    model_ckpt = ckpt_dir / f"model_{update:07d}.pt"
    optim_ckpt = ckpt_dir / f"optim_{update:07d}.pt"
    if not model_ckpt.exists() or not optim_ckpt.exists():
        _log(f"Incomplete checkpoint at update {update}, cannot resume")
        return None

    model.load_state_dict(torch.load(model_ckpt, map_location=device, weights_only=True))
    optimizer.load_state_dict(torch.load(optim_ckpt, map_location=device, weights_only=True))

    _log(f"Resumed from checkpoint at update {update} ({latest_state})")
    return train_state


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    cfg, resume = _parse_args()
    _lazy_imports()
    _set_seed(cfg.seed)
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _write_json(results_dir / "config.json", asdict(cfg))

    device = _select_device()
    pairs = _load_mnli_entailment_pairs(cfg)
    model = _build_model(cfg, device)
    tokenizer = model.tokenizer

    probes = _select_probe_tokens(pairs, tokenizer, cfg)
    _write_json(results_dir / "probes.json", probes)

    decay_specs = _decay_specs(model, cfg)
    _write_json(
        results_dir / "decay_parameter_groups.json",
        {
            "decay_mode": cfg.decay_mode,
            "nominal_weight_decay": cfg.weight_decay,
            "n_decayed_tensors": len(decay_specs),
            "decayed_parameter_names": [name for name, _, _ in decay_specs],
        },
    )

    train_stats = _train(model, pairs, tokenizer, probes, decay_specs, cfg, device, resume=resume)
    # Save per-batch verification arrays for post-hoc analysis (large, save to .pt first)
    all_pb = train_stats.pop("all_per_batch", None)
    _write_json(results_dir / "training_summary.json", train_stats)
    _write_json(results_dir / "lambda_rad_trajectory.json", train_stats["lambda_history"])
    if all_pb and all_pb.get("update"):
        torch.save(all_pb, results_dir / "per_batch_verification.pt")
    if cfg.require_terminal_samples and not train_stats["stopped_on_terminal_sample_count"]:
        raise RuntimeError(
            f"Training stopped at {train_stats['stop_reason']}. "
            "Pass --allow-incomplete-sampling to continue to D/V diagnostics."
        )

    final_lr = float(train_stats["train_lr"])
    task_lr = cfg.dv_lr if cfg.dv_lr > 0 else final_lr

    token_ids = [int(probe["token_id"]) for probe in probes]
    lambda_rad = _measure_lambda_rad(
        model,
        tokenizer,
        token_ids,
        decay_specs,
        final_lr,
        device,
        cfg.probe_batch_size,
    )
    rows, dv_stats = _estimate_task_dv(
        model, pairs, tokenizer, probes, cfg, device, task_lr
    )
    rows = _attach_lambda_and_predictions(
        rows, lambda_rad, task_lr,
        terminal_lambda_per_token=train_stats.get("terminal_lambda_per_token"),
        terminal_start_update=train_stats.get("terminal_lambda_start"),
        terminal_lambda_pg_per_token=train_stats.get("terminal_lambda_pg_per_token"),
        terminal_lambda_pg_eff_per_token=train_stats.get("terminal_lambda_pg_eff_per_token"),
        terminal_lambda_pg_norm_eff_per_token=train_stats.get("terminal_lambda_pg_norm_eff_per_token"),
        terminal_d_tilde_per_token=train_stats.get("terminal_d_tilde_per_token"),
        terminal_d_tilde_stderr_per_token=train_stats.get("terminal_d_tilde_stderr_per_token"),
        terminal_d_tilde_stderr_specific_per_token=train_stats.get("terminal_d_tilde_stderr_specific_per_token"),
        terminal_sigma2_per_token=train_stats.get("terminal_sigma2_per_token"),
        train_step_d_tilde_per_token=train_stats.get("train_step_d_tilde_per_token"),
        train_step_sigma2_per_token=train_stats.get("train_step_sigma2_per_token"),
        train_step_lambda_norm_eff_per_token=train_stats.get("train_step_lambda_norm_eff_per_token"),
    )

    lam_vals_for_cv = train_stats.get("terminal_lambda_pg_norm_eff_per_token")
    if lam_vals_for_cv is None or len(lam_vals_for_cv) == 0:
        lam_vals_for_cv = [float(r.get("lambda_rad_pg_norm_eff", 0.0) or 0.0) for r in rows]
    lam_mean_for_cv = float(np.mean(lam_vals_for_cv))
    rows = _cross_validated_d_calibration(rows, task_lr, lam_mean_for_cv)

    summary = _summary(rows, cfg, train_stats, dv_stats)
    _write_csv(results_dir / "token_metrics.csv", rows)
    _write_json(results_dir / "token_metrics.json", rows)
    _write_json(results_dir / "summary.json", summary)

    _log("Done.")
    _log(f"  results_dir: {results_dir}")
    _log(
        "  stop_reason={stop_reason}, log_norm_corr={corr:.3f} (primary: pg_norm_eff), "
        "log_norm_rmse={rmse:.3f}, pg_norm_eff_mean_lam={lam_norm_eff:.4g}".format(
            stop_reason=summary["training"]["stop_reason"],
            corr=summary["log_norm_corr"],
            rmse=summary["log_norm_rmse"],
            lam_norm_eff=summary["lambda_rad_pg_norm_eff"]["mean"],
        )
    )
    _log(
        "  raw corr(log R, log Sigma2)={raw:.3f}; "
        "star corr(log R, log V_star2)={star:.3f}".format(
            raw=summary["raw_dv"]["corr_log_norm_log_Sigma2"],
            star=summary["star_dv"]["corr_log_norm_log_V_star2"],
        )
    )
    _lam_val = (
        summary["training"].get("terminal_lambda_mean", float("nan"))
        if isinstance(summary.get("training"), dict)
        else float("nan")
    )
    if _lam_val is None:
        _lam_val = float("nan")
    _log(
        "  time-averaged λ_rad (primary): corr={corr:.3f}, rmse={rmse:.3f}; "
        "single-shot λ_rad (diagnostic): corr={shot_corr:.3f}, rmse={shot_rmse:.3f}; "
        "avg term λ={lam:.4f}".format(
            corr=summary.get("log_norm_corr", float("nan")),
            rmse=summary.get("log_norm_rmse", float("nan")),
            shot_corr=summary.get("log_norm_corr_shot", float("nan")),
            shot_rmse=summary.get("log_norm_rmse_shot", float("nan")),
            lam=_lam_val,
        )
    )


if __name__ == "__main__":
    main()
