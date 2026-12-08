"""Text encoders, MultiNLI training pairs, and virtual-update measurements."""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    CLIPConfig,
    CLIPTextModelWithProjection,
)

SEED = 20260724

MODEL_SPECS = {
    "clip_b32": {
        "id": "openai/clip-vit-base-patch32",
        "kind": "clip",
        "vision_language": True,
        "batch_size": 128,
        "dv_lr": 0.0005,
        "temperature": 0.07,
    },
    "openclip_l14": {
        "id": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        "kind": "clip",
        "vision_language": True,
        "batch_size": 96,
        "dv_lr": 0.0003,
        "temperature": 0.07,
    },
    "minilm_l12": {
        "id": "sentence-transformers/all-MiniLM-L12-v2",
        "kind": "mean",
        "batch_size": 192,
        "dv_lr": 0.002,
        "temperature": 0.05,
    },
}


def log(message: str, **payload: Any) -> None:
    if payload:
        message = f"{message} {json.dumps(payload, sort_keys=True, default=str)}"
    print(message, flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def finite_float(value: Any) -> float | None:
    x = float(value)
    return x if math.isfinite(x) else None


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, torch.Tensor):
        return json_ready(value.detach().cpu().numpy())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return finite_float(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)
    log("wrote result", path=str(path), bytes=path.stat().st_size)


@dataclass
class Encoder:
    key: str
    model_id: str
    model_revision: str | None
    kind: str
    model: torch.nn.Module
    tokenizer: Any
    device: str
    batch_size: int
    query_prefix: str = ""
    doc_prefix: str = ""
    max_length: int = 256

    @classmethod
    def load(cls, key: str, device: str | None = None) -> "Encoder":
        if key not in MODEL_SPECS:
            raise KeyError(f"unknown model key: {key}")
        spec = MODEL_SPECS[key]
        dev = device or device_name()
        model_id = spec["id"]
        log("loading model", key=key, model_id=model_id, device=dev)
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=bool(spec.get("trust_remote_code", False)),
        )
        if spec["kind"] == "clip":
            # Use the checkpoint's projection width for the text tower.
            clip_config = CLIPConfig.from_pretrained(model_id)
            clip_config.text_config.projection_dim = clip_config.projection_dim
            model = CLIPTextModelWithProjection.from_pretrained(
                model_id,
                config=clip_config.text_config,
            )
            max_length = min(77, int(getattr(tokenizer, "model_max_length", 77)))
        else:
            model_config = AutoConfig.from_pretrained(
                model_id,
                trust_remote_code=bool(spec.get("trust_remote_code", False)),
            )
            model = AutoModel.from_pretrained(
                model_id,
                config=model_config,
                trust_remote_code=bool(spec.get("trust_remote_code", False)),
            )
            max_length = min(512, int(getattr(tokenizer, "model_max_length", 512)))
        model = model.to(dev).float()
        model.eval()
        model_revision = getattr(model.config, "_commit_hash", None)
        if model_revision is None:
            model_revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
        if model_revision is None:
            try:
                from huggingface_hub import hf_hub_download

                cached_config = hf_hub_download(
                    repo_id=model_id,
                    filename="config.json",
                    local_files_only=True,
                )
                snapshot_dir = Path(cached_config).resolve().parent
                # Resolved blob paths lose the snapshot name; the un-resolved
                # cache path retains snapshots/<commit>/config.json.
                unresolved = Path(cached_config)
                if unresolved.parent.parent.name == "snapshots":
                    model_revision = unresolved.parent.name
                elif snapshot_dir.parent.name == "snapshots":
                    model_revision = snapshot_dir.name
            except Exception:
                model_revision = None
        return cls(
            key=key,
            model_id=model_id,
            model_revision=None if model_revision is None else str(model_revision),
            kind=spec["kind"],
            model=model,
            tokenizer=tokenizer,
            device=dev,
            batch_size=int(spec["batch_size"]),
            query_prefix=str(spec.get("query_prefix", "")),
            doc_prefix=str(spec.get("doc_prefix", "")),
            max_length=max_length,
        )

    def _tokenize(
        self, texts: Sequence[str], max_length: int | None = None
    ) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length or self.max_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def forward_features(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.kind == "clip":
            allowed = {"input_ids", "attention_mask", "position_ids"}
            text_inputs = {k: v for k, v in encoded.items() if k in allowed}
            out = self.model.text_model(**text_inputs, return_dict=True)
            return self.model.text_projection(out.pooler_output)
        out = self.model(**encoded, return_dict=True)
        hidden = out.last_hidden_state
        mask = encoded["attention_mask"]
        if self.kind == "mean":
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            features = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        elif self.kind == "last":
            # Pool the rightmost non-padding token for either padding direction.
            positions = mask.shape[1] - 1 - mask.flip(dims=[1]).argmax(dim=1)
            batch = torch.arange(hidden.shape[0], device=hidden.device)
            features = hidden[batch, positions]
        else:
            raise AssertionError(self.kind)
        # The MiniLM drift measurement uses a trainable projection.
        output_head = getattr(self.model, "probe_output_head", None)
        return output_head(features) if output_head is not None else features

    def forward_texts(
        self,
        texts: Sequence[str],
        role: str = "plain",
        max_length: int | None = None,
    ) -> torch.Tensor:
        prefix = self.query_prefix if role == "query" else self.doc_prefix if role == "doc" else ""
        encoded = self._tokenize([prefix + t for t in texts], max_length=max_length)
        return self.forward_features(encoded)

    def encode(
        self,
        texts: Sequence[str],
        role: str = "plain",
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> np.ndarray:
        was_training = self.model.training
        self.model.eval()
        parts: list[np.ndarray] = []
        bs = batch_size or self.batch_size
        with torch.no_grad():
            for start in range(0, len(texts), bs):
                z = self.forward_texts(texts[start : start + bs], role=role, max_length=max_length)
                parts.append(z.detach().float().cpu().numpy())
        if was_training:
            self.model.train()
        return np.concatenate(parts, axis=0).astype(np.float32, copy=False)

    def encode_token_ids(self, token_ids: Sequence[int]) -> torch.Tensor:
        assert self.kind == "mean", "direct token-id probes are only used for MiniLM"
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        assert cls_id is not None and sep_id is not None
        ids = torch.tensor(
            [[cls_id, int(token_id), sep_id] for token_id in token_ids],
            dtype=torch.long,
            device=self.device,
        )
        encoded: dict[str, torch.Tensor] = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
        }
        if "token_type_ids" in set(self.tokenizer.model_input_names):
            encoded["token_type_ids"] = torch.zeros_like(ids)
        return self.forward_features(encoded)


def load_mnli_entailment_pairs(
    max_pairs: int = 20000,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    from datasets import load_dataset

    log("loading public MultiNLI", max_pairs=max_pairs)
    dataset = load_dataset("nyu-mll/multi_nli", split="train")
    label_feature = dataset.features.get("label")
    entailment_id = 0
    if hasattr(label_feature, "str2int"):
        entailment_id = int(label_feature.str2int("entailment"))
    pairs: list[tuple[str, str]] = []
    for row in dataset:
        if int(row["label"]) == entailment_id:
            premise = str(row["premise"]).strip()
            hypothesis = str(row["hypothesis"]).strip()
            if premise and hypothesis:
                pairs.append((premise, hypothesis))
        if len(pairs) >= max_pairs:
            break
    if len(pairs) != max_pairs:
        raise RuntimeError(f"expected {max_pairs} entailment pairs, found {len(pairs)}")
    provenance = {
        "repository": "nyu-mll/multi_nli",
        "split": "train",
        "builder_name": str(getattr(dataset.info, "builder_name", "unknown")),
        "config_name": str(getattr(dataset.info, "config_name", "unknown")),
        "dataset_version": str(getattr(dataset.info, "version", "unknown")),
    }
    return pairs, provenance


def estimate_virtual_dv(
    encoder: Encoder,
    probes_fn: Callable[[], torch.Tensor],
    training_pairs: Sequence[tuple[str, str]],
    n_batches: int,
    batch_size: int,
    learning_rate: float,
    temperature: float,
    seed: int,
    progress_every: int = 16,
    empty_mps_cache: bool = False,
) -> dict[str, Any]:
    """Estimate radius-scaled D and full-vector V² under virtual SGD steps."""
    if len(training_pairs) < batch_size:
        raise ValueError("training pair pool smaller than virtual batch")
    model = encoder.model
    was_training = model.training
    model.eval()
    with torch.no_grad():
        base = probes_fn().detach().float()
    base_norm = base.norm(dim=1).clamp_min(1e-12)
    unit = base / base_norm[:, None]
    updates: list[torch.Tensor] = []
    losses: list[float] = []
    rng = random.Random(seed)

    for batch_number in range(n_batches):
        sampled = rng.sample(training_pairs, batch_size)
        model.train()
        model.zero_grad(set_to_none=True)
        anchor = encoder.forward_texts([pair[0] for pair in sampled], role="query")
        positive = encoder.forward_texts([pair[1] for pair in sampled], role="doc")
        logits = F.normalize(anchor, dim=-1) @ F.normalize(positive, dim=-1).T
        labels = torch.arange(batch_size, device=encoder.device)
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        parameters: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameters.append(parameter)
                gradients.append(parameter.grad)
        if not parameters:
            raise RuntimeError("virtual objective produced no gradients")
        with torch.no_grad():
            originals = [parameter.detach().clone() for parameter in parameters]
            torch._foreach_add_(parameters, gradients, alpha=-learning_rate)
        model.eval()
        with torch.no_grad():
            stepped = probes_fn().detach().float()
            update = (stepped - base) * base_norm[:, None]
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
        del originals
        model.zero_grad(set_to_none=True)
        updates.append(update.cpu())
        losses.append(float(loss.detach().cpu()))
        if empty_mps_cache and encoder.device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if (batch_number + 1) % progress_every == 0 or batch_number + 1 == n_batches:
            log(
                "virtual D/V progress",
                model=encoder.key,
                completed=batch_number + 1,
                total=n_batches,
                loss=float(np.mean(losses[-progress_every:])),
            )

    model.eval()
    with torch.no_grad():
        restored = probes_fn().detach().float()
    restoration_error = float(((restored - base).norm(dim=1) / base_norm).max().detach().cpu())
    if was_training:
        model.train()

    stacked = torch.stack(updates, dim=0).float()
    mean_update = stacked.mean(dim=0)
    centered = stacked - mean_update[None, :, :]
    d_batch = torch.einsum("bpd,pd->bp", stacked, unit.cpu())
    d_tilde = d_batch.mean(dim=0)
    centered_energy = centered.square().sum(dim=2)
    v_tilde2 = centered_energy.mean(dim=0)
    tcrit = float(stats.t.ppf(0.975, n_batches - 1))
    d_se = d_batch.std(dim=0, unbiased=True) / math.sqrt(n_batches)
    v_se = centered_energy.std(dim=0, unbiased=True) / math.sqrt(n_batches)

    return {
        "base_embeddings": base.detach().cpu(),
        "base_norm": base_norm.detach().cpu().numpy(),
        "D_batch": d_batch.numpy(),
        "V_centered_energy_batch": centered_energy.numpy(),
        "D_tilde": d_tilde.numpy(),
        "D_ci_low": (d_tilde - tcrit * d_se).numpy(),
        "D_ci_high": (d_tilde + tcrit * d_se).numpy(),
        "V_tilde2": v_tilde2.numpy(),
        "V_ci_low_approx": torch.clamp(v_tilde2 - tcrit * v_se, min=0).numpy(),
        "V_ci_high_approx": (v_tilde2 + tcrit * v_se).numpy(),
        "losses": losses,
        "restoration_max_relative_probe_error": restoration_error,
        "estimator": {
            "delta_tilde": "R * (z_after_virtual_SGD - z_before)",
            "D_tilde": "mean_b(delta_tilde_b) dot z_hat",
            "V_tilde2": "mean_b ||delta_tilde_b - mean_b(delta_tilde_b)||_2^2",
            "variance_denominator": "B (Monte Carlo population convention)",
            "D_ci": "two-sided 95% t interval over independent virtual minibatches",
            "V_ci": (
                "approximate two-sided 95% t interval over centered per-batch "
                "energies; centered on the full-sample mean update"
            ),
        },
    }


def runtime_metadata() -> dict[str, Any]:
    import scipy
    import transformers

    metadata = {
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "device": device_name(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        metadata["cuda_device_name"] = torch.cuda.get_device_name(0)
    return metadata
