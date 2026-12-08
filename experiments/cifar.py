"""Measure image update variability against human and model uncertainty on CIFAR-10H."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor, SiglipModel, SiglipProcessor

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR       = Path("outputs/cifar")
HF_DATASET        = "MKZuziak/cifar10h"
HF_SPLIT          = "test"
MAX_EXAMPLES      = 10000
SEED              = 42
N_NORM_BINS       = 8
IMAGES_PER_BIN    = 32        # ~256 probes per model
DV_N_BATCHES      = 48
DV_BATCH_SIZE     = 32
DV_LR             = 5e-4
TEMPERATURE       = 0.07
PROBE_BATCH       = 128

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
PROMPT_TEMPLATES = ["a photo of a {}",]

MODELS: list[dict[str, str]] = [
    # --- OpenAI CLIP (4 variants) ---
    {"name": "CLIP ViT-B/32",              "id": "openai/clip-vit-base-patch32"},
    {"name": "CLIP ViT-B/16",              "id": "openai/clip-vit-base-patch16"},
    {"name": "CLIP ViT-L/14",              "id": "openai/clip-vit-large-patch14"},
    {"name": "CLIP ViT-L/14@336px",        "id": "openai/clip-vit-large-patch14-336"},
    # --- OpenCLIP LAION-2B ---
    {"name": "OpenCLIP ViT-B/32",          "id": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"},
    {"name": "OpenCLIP ViT-L/14",          "id": "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"},
    {"name": "OpenCLIP ViT-H/14",          "id": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"},
    # --- MetaCLIP (4 scales) ---
    {"name": "MetaCLIP ViT-B/32",          "id": "facebook/metaclip-b32-fullcc2.5b"},
    {"name": "MetaCLIP ViT-B/16",          "id": "facebook/metaclip-b16-fullcc2.5b"},
    {"name": "MetaCLIP ViT-L/14",          "id": "facebook/metaclip-l14-fullcc2.5b"},
    {"name": "MetaCLIP ViT-H/14",          "id": "facebook/metaclip-h14-fullcc2.5b"},
    # --- SigLIP (3 scales) ---
    {"name": "SigLIP Base Patch16/384",    "id": "google/siglip-base-patch16-384"},
    {"name": "SigLIP Large Patch16/384",   "id": "google/siglip-large-patch16-384"},
    {"name": "SigLIP SO400M Patch14/384",  "id": "google/siglip-so400m-patch14-384"},
]

# ---------------------------------------------------------------------------
# GPU selection
# ---------------------------------------------------------------------------

def pick_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        best_idx, best_free = 0, -1
        for line in out.strip().splitlines():
            idx_str, free_str = line.split(",")
            idx, free = int(idx_str.strip()), int(free_str.strip())
            if free > best_free:
                best_free = free
                best_idx = idx
        device = f"cuda:{best_idx}"
        print(f"GPU selection: {device} ({best_free} MiB free)", flush=True)
        return device
    except Exception:
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# CIFAR-10H data loading
# ---------------------------------------------------------------------------

def _first_present(example: dict[str, Any], names: list[str]) -> str | None:
    for name in names:
        if name in example:
            return name
    return None


def load_cifar10h(max_examples: int):
    try:
        ds = load_dataset(HF_DATASET, split=HF_SPLIT)
    except ValueError:
        ds_dict = load_dataset(HF_DATASET)
        split_used = "test" if "test" in ds_dict else next(iter(ds_dict.keys()))
        ds = ds_dict[split_used]
    if max_examples > 0:
        ds = ds.select(range(min(max_examples, len(ds))))
    first = ds[0]

    image_key = _first_present(first, ["image", "img", "images"])
    prob_key  = _first_present(first, ["soft_label", "expert_probs", "probs", "probabilities", "human_probs"])
    label_key = _first_present(first, ["label", "true_label", "fine_label", "labels"])
    assert image_key is not None, f"No image field: {list(first.keys())}"
    assert prob_key is not None, f"No soft-label field: {list(first.keys())}"

    images = [ex[image_key] for ex in ds]
    probs = np.asarray([ex[prob_key] for ex in ds], dtype=np.float64)
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0] = 1.0
    probs = probs / row_sums
    labels = np.asarray([ex[label_key] for ex in ds], dtype=np.int64) if label_key is not None else None
    return images, probs, labels


# ---------------------------------------------------------------------------
# Model helpers (transformers API)
# ---------------------------------------------------------------------------

def _tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out.float()
    return out.pooler_output.float()


def is_siglip(model_id: str) -> bool:
    return "siglip" in model_id.lower()


def load_model(model_id: str, device: str):
    if is_siglip(model_id):
        model = SiglipModel.from_pretrained(model_id).to(device)
        processor = SiglipProcessor.from_pretrained(model_id)
    else:
        model = CLIPModel.from_pretrained(model_id).to(device)
        processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def image_forward(model, processor, images: list[Any], device: str,
                  no_grad: bool = False) -> torch.Tensor:
    inputs = processor(images=images, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        return _tensor(model.get_image_features(pixel_values))


def text_forward(model, processor, texts: list[str], device: str,
                 no_grad: bool = False) -> torch.Tensor:
    text_options = {"padding": True, "truncation": True}
    if model.config.model_type == "siglip":
        # SigLIP pools the last position, including padding. Match pretraining.
        text_options.update(
            padding="max_length",
            max_length=model.config.text_config.max_position_embeddings,
        )
    inputs = processor(text=texts, return_tensors="pt", **text_options)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        return _tensor(model.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask))


def encode_images(model, processor, images: list[Any], device: str,
                  batch_size: int = PROBE_BATCH) -> torch.Tensor:
    """Encode images with no_grad, return pre-normalization embeddings.
    Saves/restores training state so it is safe to call mid-training."""
    was_training = model.training
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i : i + batch_size]
            z = image_forward(model, processor, batch_imgs, device, no_grad=True)
            parts.append(z.float())
    if was_training:
        model.train()
    return torch.cat(parts, dim=0)


def get_logit_scale(model, model_id: str) -> float:
    """Both CLIP and SigLIP store the logarithm of the logit multiplier."""
    return float(model.logit_scale.exp().detach().cpu().item())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def entropy(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


# ---------------------------------------------------------------------------
# Norm-stratified probe selection
# ---------------------------------------------------------------------------

def select_probe_images(
    all_norms: np.ndarray,
    n_bins: int,
    per_bin: int,
    seed: int,
):
    """Bin by norm, sample per_bin per bin. Returns selected indices."""
    rng = np.random.default_rng(seed)
    order = np.argsort(all_norms)
    bins = np.array_split(order, n_bins)

    selected: list[int] = []
    print(f"  Norm range: [{all_norms.min():.3f}, {all_norms.max():.3f}]", flush=True)
    for b_idx, bin_indices in enumerate(bins):
        n_sample = min(per_bin, len(bin_indices))
        chosen = rng.choice(bin_indices, size=n_sample, replace=False).tolist()
        selected.extend(chosen)
        b_norms = all_norms[bin_indices]
        print(f"  Bin {b_idx}: norm [{b_norms.min():.3f}, {b_norms.max():.3f}] "
              f"→ {n_sample} probes", flush=True)

    rng.shuffle(selected)
    print(f"  Selected {len(selected)} probe images from {n_bins} norm bins.", flush=True)
    return selected


# ---------------------------------------------------------------------------
# Ṽ² / D̃ estimation
# ---------------------------------------------------------------------------

def estimate_vtilde(
    model, processor,
    probe_images: list[Any],
    train_images: list[Any],
    train_labels: np.ndarray,
    device: str,
    model_id: str,
    dv_lr: float,
    dv_n_batches: int,
    dv_batch_size: int,
    temperature: float,
    seed: int,
):
    """Virtual SGD steps with image-text contrastive loss. Returns D̃, Ṽ² arrays."""
    for p in model.parameters():
        p.requires_grad = True

    # Base probe embeddings
    model.eval()
    base_z = encode_images(model, processor, probe_images, device)
    base_norms = base_z.norm(dim=1).clamp_min(1e-12)
    unit = base_z / base_norms[:, None]

    # Pre-compute text prototypes for all 10 classes
    all_prompts = []
    for cls_name in CLASS_NAMES:
        for tmpl in PROMPT_TEMPLATES:
            all_prompts.append(tmpl.format(cls_name))
    model.eval()
    with torch.no_grad():
        text_proto = text_forward(model, processor, all_prompts, device, no_grad=True)
        text_proto = text_proto.reshape(len(CLASS_NAMES), len(PROMPT_TEMPLATES), -1).mean(dim=1)
        text_proto = text_proto.detach()

    n_train = len(train_images)
    assert n_train >= dv_batch_size, f"Need at least {dv_batch_size} train images, got {n_train}"

    rng = random.Random(seed + 17)
    samples: list[torch.Tensor] = []

    print(f"  Estimating Ṽ²/D̃: {dv_n_batches} batches, lr={dv_lr:g}, "
          f"batch_size={dv_batch_size}", flush=True)
    t0 = time.perf_counter()
    model.train()

    for b in range(dv_n_batches):
        idxs = rng.sample(range(n_train), dv_batch_size)
        batch_imgs = [train_images[i] for i in idxs]
        batch_lbls = train_labels[idxs]

        model.zero_grad(set_to_none=True)

        z_img = image_forward(model, processor, batch_imgs, device, no_grad=False)
        z_txt = text_proto.to(device)

        u = F.normalize(z_img, dim=-1)
        v = F.normalize(z_txt, dim=-1)
        sim = (u @ v.T) / temperature
        loss = F.cross_entropy(sim, torch.tensor(batch_lbls, device=device))
        loss.backward()

        # Virtual SGD step
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.data.sub_(dv_lr * p.grad)

        z_stepped = encode_images(model, processor, probe_images, device)

        # Undo step
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.data.add_(dv_lr * p.grad)

        model.zero_grad(set_to_none=True)

        delta_tilde = (z_stepped.to(base_z.device) - base_z) * base_norms[:, None]
        samples.append(delta_tilde.detach().cpu().float())

        if b == 0 or (b + 1) % max(1, dv_n_batches // 6) == 0:
            print(f"    batch {b+1}/{dv_n_batches}  loss={float(loss.item()):.4f}  "
                  f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    stacked = torch.stack(samples, dim=0).float()         # [M, P, d]
    mu = stacked.mean(dim=0)                               # [P, d]
    centered = stacked - mu.unsqueeze(0)
    v2 = centered.pow(2).sum(dim=2).mean(dim=0)            # [P] = Tr(Cov(Δz̃))
    d_tilde = (mu.to(unit.device) * unit).sum(dim=1).cpu() # [P]

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return d_tilde.numpy(), v2.numpy()


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model_info: dict[str, str],
    all_images: list[Any],
    all_probs: np.ndarray,
    all_labels: np.ndarray,
    h_ent: np.ndarray,
    h_maj: np.ndarray,
    device: str,
) -> dict[str, Any]:
    name = model_info["name"]
    model_id = model_info["id"]
    print(f"\n{'='*60}\n{name} ({model_id})\n{'='*60}", flush=True)

    model, processor = load_model(model_id, device)
    model_revision = getattr(model.config, "_commit_hash", None)
    print(f"  Model loaded.", flush=True)

    # Encode all images for norm stratification
    print(f"  Encoding {len(all_images)} images for norm stratification...", flush=True)
    t0 = time.perf_counter()
    all_norms = encode_images(model, processor, all_images, device).norm(dim=1).cpu().numpy()
    print(f"  Done in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Select probe images (norm-stratified)
    probe_idxs = select_probe_images(all_norms, N_NORM_BINS, IMAGES_PER_BIN, SEED)
    probe_images = [all_images[i] for i in probe_idxs]
    probe_labels = all_labels[probe_idxs]

    # Zero-shot classification for model entropy
    logit_scale = get_logit_scale(model, model_id)
    text_prompts = []
    for cls_name in CLASS_NAMES:
        for tmpl in PROMPT_TEMPLATES:
            text_prompts.append(tmpl.format(cls_name))
    model.eval()
    with torch.no_grad():
        text_z = text_forward(model, processor, text_prompts, device, no_grad=True)
        text_z = F.normalize(text_z.reshape(len(CLASS_NAMES), len(PROMPT_TEMPLATES), -1).mean(dim=1), dim=-1)
        probe_z = encode_images(model, processor, probe_images, device)
        probe_logits = logit_scale * (F.normalize(probe_z, dim=-1) @ text_z.T)
        probe_probs_model = F.softmax(probe_logits, dim=-1).cpu().numpy()
    probe_ment = entropy(probe_probs_model)
    probe_pred = probe_probs_model.argmax(axis=1)
    probe_correct = (probe_pred == probe_labels).astype(np.float64)

    # Estimate Ṽ² and D̃
    print(f"  Running Ṽ²/D̃ estimation on {len(probe_images)} probe images...", flush=True)
    D_arr, V2_arr = estimate_vtilde(
        model, processor, probe_images,
        all_images, all_labels,
        device, model_id,
        dv_lr=DV_LR, dv_n_batches=DV_N_BATCHES,
        dv_batch_size=DV_BATCH_SIZE, temperature=TEMPERATURE,
        seed=SEED,
    )

    # Free model
    del model, processor
    torch.cuda.empty_cache()

    # Compile results
    probe_norms_pretrain = all_norms[probe_idxs]
    probe_h_ent = h_ent[probe_idxs]
    probe_h_maj = h_maj[probe_idxs]

    rows = []
    for i in range(len(probe_images)):
        rows.append({
            "probe_idx": int(probe_idxs[i]),
            "pretrain_norm": float(probe_norms_pretrain[i]),
            "human_entropy": float(probe_h_ent[i]),
            "human_majority": float(probe_h_maj[i]),
            "model_entropy": float(probe_ment[i]),
            "model_correct": float(probe_correct[i]),
            "reference_label": int(probe_labels[i]),
            "D_tilde": float(D_arr[i]),
            "V_tilde2": float(V2_arr[i]),
        })

    model_dir = RESULTS_DIR / name.replace(" ", "_").replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "probe_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # Correlations
    D_all = np.array([r["D_tilde"] for r in rows])
    V_all = np.array([r["V_tilde2"] for r in rows])
    norms = np.array([r["pretrain_norm"] for r in rows])
    h_ent_arr = np.array([r["human_entropy"] for r in rows])
    h_maj_arr = np.array([r["human_majority"] for r in rows])
    m_ent_arr = np.array([r["model_entropy"] for r in rows])
    finite = np.isfinite(D_all) & np.isfinite(V_all)

    corrs = {
        "r_V2_norm":            pearson(V_all[finite], norms[finite]),
        "r_D_norm":             pearson(D_all[finite], norms[finite]),
        "r_V2_human_entropy":   pearson(V_all[finite], h_ent_arr[finite]),
        "r_D_human_entropy":    pearson(D_all[finite], h_ent_arr[finite]),
        "r_V2_human_majority":  pearson(V_all[finite], h_maj_arr[finite]),
        "r_D_human_majority":   pearson(D_all[finite], h_maj_arr[finite]),
        "r_V2_model_entropy":   pearson(V_all[finite], m_ent_arr[finite]),
        "r_D_model_entropy":    pearson(D_all[finite], m_ent_arr[finite]),
        "r_norm_human_entropy": pearson(norms[finite], h_ent_arr[finite]),
        "r_norm_model_entropy": pearson(norms[finite], m_ent_arr[finite]),
        "r_V2_D":               pearson(V_all[finite], D_all[finite]),
    }

    summary = {
        "name": name, "model_id": model_id,
        "processing_version": "native_text_and_exp_logit_scale_v2",
        "model_revision": model_revision,
        "model_entropy_logit_multiplier": logit_scale,
        "text_padding": "max_length" if is_siglip(model_id) else "longest",
        "virtual_objective_temperature": TEMPERATURE,
        "n_probes": len(rows), "n_finite": int(finite.sum()),
        "dv_n_batches": DV_N_BATCHES, "dv_batch_size": DV_BATCH_SIZE, "dv_lr": DV_LR,
        "correlations": corrs,
    }
    with open(model_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Scatter plots
    for x_key, y_key, xlabel, ylabel, fname in [
        ("V_tilde2", "human_entropy", "Ṽ²", "human label entropy (nats)", "v2_vs_human_entropy.png"),
        ("V_tilde2", "model_entropy", "Ṽ²", "model softmax entropy", "v2_vs_model_entropy.png"),
        ("D_tilde", "human_entropy", "D̃", "human label entropy (nats)", "d_vs_human_entropy.png"),
        ("pretrain_norm", "V_tilde2", "pretrain norm R", "Ṽ²", "norm_vs_v2.png"),
        ("V_tilde2", "human_majority", "Ṽ²", "human majority prob", "v2_vs_human_majority.png"),
    ]:
        x = np.array([r[x_key] for r in rows])
        y = np.array([r[y_key] for r in rows])
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.scatter(x, y, s=8, alpha=0.3, linewidths=0)
        if len(x) > 1 and np.std(x) > 0:
            coef = np.polyfit(x, y, deg=1)
            xs = np.linspace(float(x.min()), float(x.max()), 100)
            ax.plot(xs, coef[0] * xs + coef[1], color="black", lw=1.5)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(f"{name}: r={pearson(x, y):+.4f}")
        fig.tight_layout(); fig.savefig(model_dir / fname, dpi=180); plt.close(fig)

    print(f"  r(V², human_entropy)  = {corrs['r_V2_human_entropy']:+.4f}", flush=True)
    print(f"  r(V², model_entropy)  = {corrs['r_V2_model_entropy']:+.4f}", flush=True)
    print(f"  r(V², norm)           = {corrs['r_V2_norm']:+.4f}", flush=True)
    print(f"  r(V², D)              = {corrs['r_V2_D']:+.4f}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global RESULTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=[m["id"] for m in MODELS])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", help="Explicit torch device, e.g. cuda:0 within CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = args.device if args.device is not None else pick_gpu()
    print(f"Device: {device}", flush=True)

    print("Loading CIFAR-10H...", flush=True)
    all_images, all_probs, all_labels = load_cifar10h(MAX_EXAMPLES)
    h_ent = entropy(all_probs)
    h_maj = all_probs.max(axis=1)
    print(f"Loaded {len(all_images):,} images.  "
          f"Human entropy: [{h_ent.min():.3f}, {h_ent.max():.3f}]", flush=True)

    all_results: list[dict[str, Any]] = []
    for m in MODELS:
        if args.models and m["id"] not in args.models:
            continue
        try:
            result = evaluate_model(m, all_images, all_probs, all_labels, h_ent, h_maj, device)
            all_results.append(result)
        except Exception as e:
            print(f"\n  FAILED: {m['name']} ({m['id']}): {e}", flush=True)
            all_results.append({"name": m["name"], "model_id": m["id"], "error": str(e)})
        # Incremental save
        with open(RESULTS_DIR / "all_models_summary.json", "w") as f:
            json.dump(all_results, f, indent=2)

    # Summary bar chart (skip failed models)
    ok = [r for r in all_results if "correlations" in r]
    names = [r["name"] for r in ok]
    r_v2_he = [r["correlations"]["r_V2_human_entropy"] for r in ok]
    r_v2_me = [r["correlations"]["r_V2_model_entropy"] for r in ok]
    r_norm_he = [r["correlations"]["r_norm_human_entropy"] for r in ok]
    r_v2_d = [r["correlations"]["r_V2_D"] for r in ok]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, vals, title in [
        (axes[0, 0], r_v2_he, "r(Ṽ², human entropy)"),
        (axes[0, 1], r_v2_me, "r(Ṽ², model entropy)"),
        (axes[1, 0], r_norm_he, "r(R, human entropy)"),
        (axes[1, 1], r_v2_d, "r(Ṽ², D̃)"),
    ]:
        colors = ["#D85A30" if v < 0 else "#2678B9" for v in vals]
        ax.barh(range(len(names)), vals, color=colors, height=0.6)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel(title)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cross_model_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{'='*60}")
    print("CROSS-MODEL SUMMARY: r(Ṽ², human entropy)")
    print(f"{'='*60}")
    for r in all_results:
        if "correlations" in r:
            print(f"  {r['name']:30s}  r={r['correlations']['r_V2_human_entropy']:+.4f}", flush=True)
        else:
            print(f"  {r['name']:30s}  FAILED: {r.get('error', 'unknown')}", flush=True)
    print(f"\nResults in: {RESULTS_DIR}", flush=True)
    if any("error" in row for row in all_results):
        raise SystemExit("One or more models failed; inspect all_models_summary.json")


if __name__ == "__main__":
    main()
