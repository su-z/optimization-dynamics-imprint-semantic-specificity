#!/usr/bin/env python3
"""Run exploratory BEIR retrieval sweeps over the document norm exponent."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from gpu_utils import get_free_gpu

# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------

BEIR_EVAL_KWARGS = dict(k_values=[1, 3, 5, 10, 100])


@dataclass
class ModelBackend:
    name: str
    load: callable
    encode_batch: callable     # (texts: list[str], model, processor, device, batch_size) -> np.ndarray
    query_prefix: str = ""      # prepended to queries (e.g. "query: " for E5)
    doc_prefix: str = ""        # prepended to corpus docs (e.g. "passage: " for E5)


def _load_clip(device: str):
    from transformers import CLIPModel, CLIPProcessor
    model_id = "openai/clip-vit-base-patch32"
    print(f"Loading CLIP ({model_id}) on {device} …")
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()
    return model, processor


def _encode_batch_clip(texts: list[str], model, processor, device: str,
                       batch_size: int) -> np.ndarray:
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        inputs = processor(text=chunk, return_tensors="pt",
                           padding=True, truncation=True).to(device)
        text_inputs = {k: v for k, v in inputs.items()
                       if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            out = model.get_text_features(**text_inputs)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        embs.append(out.cpu().float().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


def _load_minilm_l12(device: str):
    from transformers import AutoModel, AutoTokenizer
    model_id = "sentence-transformers/all-MiniLM-L12-v2"
    print(f"Loading MiniLM-L12 ({model_id}) on {device} …")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()
    return model, tokenizer


def _encode_batch_mean_pool(texts: list[str], model, tokenizer, device: str,
                            batch_size: int) -> np.ndarray:
    """Mean-pool the unmasked tokens in each sequence."""
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        inputs = tokenizer(chunk, return_tensors="pt",
                           padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model(**inputs)
        tok = out.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        mean = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-12)
        embs.append(mean.cpu().float().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


BACKENDS = {
    "clip": ModelBackend("clip", _load_clip, _encode_batch_clip),
    "minilm-l12": ModelBackend("minilm-l12", _load_minilm_l12, _encode_batch_mean_pool),
}

# ---------------------------------------------------------------------------
# Similarity metrics
# ---------------------------------------------------------------------------

METRICS = ["cosine", "dot", "euclidean", "weighted_cosine"]

METRIC_LABELS = {
    "cosine":          "Cosine",
    "dot":             "Dot (unnorm.)",
    "euclidean":       "Euclidean",
    "weighted_cosine": "Norm-weighted cosine",
}

ALPHA_SWEEP_VALUES = [-3.0, -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.3, -0.2, -0.1,
                      0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def compute_scores(
    q_emb: np.ndarray,       # (D,)
    corpus_embs: np.ndarray, # (N, D)
    metric: str,
    alpha: float = 0.5,
) -> np.ndarray:             # (N,)  higher = more relevant
    if metric == "cosine":
        q_u = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        c_u = corpus_embs / (np.linalg.norm(corpus_embs, axis=1, keepdims=True) + 1e-12)
        return (c_u @ q_u).astype(np.float32)

    if metric == "dot":
        return (corpus_embs @ q_emb).astype(np.float32)

    if metric == "euclidean":
        # Negated squared Euclidean = -||c - q||²
        c_n2 = np.linalg.norm(corpus_embs, axis=1) ** 2
        q_n2 = np.linalg.norm(q_emb) ** 2
        return (-(c_n2 + q_n2 - 2 * (corpus_embs @ q_emb))).astype(np.float32)

    if metric == "weighted_cosine":
        q_u = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        c_n = np.linalg.norm(corpus_embs, axis=1)
        c_u = corpus_embs / (c_n[:, None] + 1e-12)
        return ((c_u @ q_u) * (c_n ** alpha)).astype(np.float32)

    raise ValueError(f"Unknown metric: {metric!r}")


def compute_scores_precomputed(
    q_norm: float,
    q_dot_product: np.ndarray,  # (N,)  corpus @ q_emb  (unnormalized dot)
    cos_sims: np.ndarray,       # (N,)  unit-cosine similarities
    c_norms: np.ndarray,        # (N,)  corpus embedding norms
    metric: str,
    alpha: float = 0.5,
) -> np.ndarray:
    """Score documents using precomputed norms and dot products."""
    if metric == "cosine":
        return cos_sims
    if metric == "dot":
        return q_dot_product
    if metric == "euclidean":
        return -((c_norms ** 2) + (q_norm ** 2) - 2 * q_dot_product)
    if metric == "weighted_cosine":
        return cos_sims * (c_norms ** alpha)
    raise ValueError(f"Unknown metric: {metric!r}")


# ---------------------------------------------------------------------------
# BEIR evaluation
# ---------------------------------------------------------------------------

def load_beir(dataset: str, data_dir: Path):
    """Download (if needed) and load a BEIR dataset."""
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_path = data_dir / dataset

    if not data_path.exists():
        print(f"Downloading BEIR/{dataset} …")
        util.download_and_unzip(url, str(data_dir))
        print("  ✓ downloaded")

    print(f"Loading BEIR/{dataset} …")
    corpus, queries, qrels = GenericDataLoader(data_folder=str(data_path)).load(split="test")
    print(f"  corpus: {len(corpus):,} docs  |  queries: {len(queries):,}"
          f"  |  qrels: {sum(len(v) for v in qrels.values()):,} judgments")

    # Validate
    if not queries:
        # Some BEIR datasets don't have a test split; try the dev split
        print("  test split empty, trying 'dev' …")
        corpus, queries, qrels = GenericDataLoader(data_folder=str(data_path)).load(split="dev")
        print(f"  dev  corpus: {len(corpus):,} docs  |  queries: {len(queries):,}")

    if not queries:
        sys.exit(f"❌ BEIR/{dataset} has no queries in test or dev split.")

    return corpus, queries, qrels


def doc_text(doc: dict) -> str:
    """Build a single string from a BEIR document dict."""
    title = (doc.get("title") or "").strip()
    text  = (doc.get("text")  or "").strip()
    if title and text:
        return f"{title} {text}"
    return title or text


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def encode_corpus(
    corpus: dict,
    backend: ModelBackend,
    model, processor,
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Encode corpus and precompute norms + unit vectors."""
    t0 = time.time()
    doc_texts = [doc_text(corpus[doc_id]) for doc_id in sorted(corpus.keys())]
    if backend.doc_prefix:
        doc_texts = [f"{backend.doc_prefix}{t}" for t in doc_texts]
    doc_ids = sorted(corpus.keys())

    print(f"Encoding {len(doc_texts):,} corpus docs …")
    corpus_embs = backend.encode_batch(doc_texts, model, processor, device, batch_size)
    print(f"  ✓ done in {time.time()-t0:.0f}s  shape={corpus_embs.shape}")

    c_norms = np.linalg.norm(corpus_embs, axis=1).astype(np.float32)
    c_unit  = corpus_embs / (c_norms[:, None] + 1e-12)
    return corpus_embs, c_norms, c_unit, doc_ids


def evaluate(
    *,
    backend: ModelBackend,
    model, processor,
    device: str,
    corpus: dict,
    queries: dict,
    qrels: dict,
    metrics: list[str],
    alpha: float,
    n_queries: int | None,
    batch_size: int,
    quiet: bool,
    corpus_embs: np.ndarray | None = None,
    c_norms: np.ndarray | None = None,
    c_unit: np.ndarray | None = None,
    doc_ids: list | None = None,
) -> dict:
    from beir.retrieval.evaluation import EvaluateRetrieval

    N = len(corpus)
    qids = sorted(queries.keys())[:n_queries] if n_queries else sorted(queries.keys())
    nq = len(qids)

    if not quiet:
        print(f"\nEvaluating {nq}/{len(queries)} queries  |  metric(s): {metrics}"
              f"  |  corpus: {N:,} docs")

    # Encode corpus (skip if pre-computed)
    if corpus_embs is None:
        corpus_embs, c_norms, c_unit, doc_ids = encode_corpus(
            corpus, backend, model, processor, device, batch_size,
        )
    assert c_norms is not None and c_unit is not None and doc_ids is not None

    # -- Per-query evaluation ------------------------------------------------
    results_by_metric: dict[str, dict] = {m: {qid: {} for qid in qids} for m in metrics}

    for idx, qid in enumerate(qids):
        query_text = queries[qid]
        if backend.query_prefix:
            query_text = f"{backend.query_prefix}{query_text}"

        # Single-query encode
        with torch.no_grad():
            q_emb_batch = backend.encode_batch(
                [query_text], model, processor, device, batch_size
            )
        q_emb = q_emb_batch[0]

        # Precompute decomposition (shared across metrics)
        q_norm = float(np.linalg.norm(q_emb))
        q_unit = q_emb / (q_norm + 1e-12)
        cos_sims = (c_unit @ q_unit).astype(np.float32)               # (N,)
        q_dot_prod = (corpus_embs @ q_emb).astype(np.float32)          # (N,)

        for m in metrics:
            scores = compute_scores_precomputed(
                q_norm, q_dot_prod, cos_sims, c_norms, m, alpha=alpha,
            )
            # Sort descending → dict of {doc_id: float(score)}
            top_k = min(N, 1000)
            top_idx = np.argsort(scores)[::-1][:top_k]
            results_by_metric[m][qid] = {
                doc_ids[i]: float(scores[i]) for i in top_idx
            }

        if (idx + 1) % 10 == 0 and not quiet:
            print(f"  queries {idx+1}/{nq}")

    # -- BEIR evaluation ------------------------------------------------------
    print("\nComputing IR metrics …")
    evaluator = EvaluateRetrieval()
    final: dict = {}

    for m in metrics:
        ndcg, _map, recall, pres = evaluator.evaluate(
            qrels, results_by_metric[m], **BEIR_EVAL_KWARGS
        )
        # evaluate_custom with metric="mrr" returns a dict like {"MRR@10": 0.85}
        mrr_dict = evaluator.evaluate_custom(
            qrels, results_by_metric[m], k_values=[10], metric="mrr"
        )

        row: dict[str, float] = {}
        for d in ndcg:
            row[d] = float(ndcg[d])
        for d in recall:
            row[d] = float(recall[d])
        for d in pres:
            row[d] = float(pres[d])
        for key, val in mrr_dict.items():
            row[key] = float(val)

        final[m] = row

        lbl = METRIC_LABELS.get(m, m)
        n5  = row.get("NDCG@10", 0.0)
        r100 = row.get("Recall@100", 0.0)
        print(f"  {lbl:<22s}  NDCG@10={n5:.4f}  Recall@100={r100:.4f}")

    return final


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_metrics_comparison(
    results: dict,      # {metric: {metric_name: value}}
    dataset: str,
    model_name: str,
    out_path: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_to_plot = ["NDCG@10", "Recall@100", "MRR@10", "P@10"]
    present = [m for m in metrics_to_plot if any(m in r for r in results.values())]
    if not present:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(present))
    n = len(results)
    width = 0.7 / n
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    for i, (m, vals) in enumerate(results.items()):
        means = [vals.get(p, 0.0) for p in present]
        ax.bar(x + (i - (n-1)/2) * width, means, width,
               label=METRIC_LABELS.get(m, m), color=colors[i % len(colors)], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(present, fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(f"BEIR/{dataset}  ·  {model_name}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out_path}")


def plot_alpha_sweep(
    sweep: dict,          # {alpha: {metric_name: value}}
    dataset: str,
    model_name: str,
    out_path: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = sorted(sweep)
    n5s = [sweep[a]["NDCG@10"] for a in alphas]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(alphas, n5s, "o-", color="#55A868", linewidth=2, markersize=4)
    ax.set_xlabel(r"Norm exponent $\alpha$", fontsize=10)
    ax.set_ylabel("NDCG@10", fontsize=10)
    ax.set_title(f"α sweep  ·  BEIR/{dataset}  ·  {model_name}", fontsize=11, fontweight="bold")
    ax.axvline(0, color="#cccccc", linewidth=0.8)
    best_a = max(sweep, key=lambda a: sweep[a]["NDCG@10"])
    ax.axhline(sweep[0]["NDCG@10"], color="#4C72B0", linestyle="--", linewidth=1,
               label=f"cosine (α=0)")
    ax.scatter([best_a], [sweep[best_a]["NDCG@10"]], s=80, color="#c0392b", zorder=5)
    ax.annotate(f"α={best_a:g}", xy=(best_a, sweep[best_a]["NDCG@10"]),
                xytext=(5, 5), textcoords="offset points", fontsize=9, color="#c0392b")
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"α-sweep plot → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

OUT_DIR = Path("outputs/beir")


def main() -> int:
    p = argparse.ArgumentParser(
        description="BEIR retrieval with norm-weighted cosine analysis"
    )
    p.add_argument("--model", default="clip", choices=list(BACKENDS),
                   help="Text encoder (default: clip)")
    p.add_argument("--dataset", default="scifact",
                   help="BEIR dataset name (default: scifact)")
    p.add_argument("--metric", choices=["cosine", "dot", "euclidean",
                                        "weighted_cosine", "all"],
                   default="all",
                   help="Similarity metric; 'all' runs all four (default: all)")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Norm exponent for weighted_cosine (default: 0.5)")
    p.add_argument("--alpha-sweep", action="store_true",
                   help="Sweep α over predefined values")
    p.add_argument("--run-stamp", help="Shared timestamp for this run's output files")
    p.add_argument("--n-queries", type=int, default=None,
                   help="Subsample queries for faster evaluation")
    p.add_argument("--batch-size", type=int, default=64,
                   help="Encoding batch size (default: 64)")
    p.add_argument("--data-dir", type=Path, default=Path("data/beir"),
                   help="BEIR dataset cache directory (default: data/beir)")
    p.add_argument("--quiet", action="store_true",
                   help="Less verbose output")
    p.add_argument("--plot", action="store_true",
                   help="Generate comparison bar plot")
    args = p.parse_args()

    # -- Backend -----------------------------------------------------------
    backend = BACKENDS[args.model]
    device = get_free_gpu() if torch.cuda.is_available() else "cpu"
    model, processor = backend.load(device)

    # -- Load BEIR dataset -------------------------------------------------
    try:
        from beir import util
        _ = util
    except ImportError:
        sys.exit("❌ beir not installed. Run:  pip install beir")

    corpus, queries, qrels = load_beir(args.dataset, args.data_dir)

    metrics = METRICS if args.metric == "all" else [args.metric]
    timestamp = args.run_stamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # =====================================================================
    # Branch A: α sweep
    # =====================================================================
    if args.alpha_sweep:
        print(f"\n{'='*60}")
        print(f"α sweep  ·  {args.model}  ·  BEIR/{args.dataset}")
        print(f"{'='*60}")

        # Encode corpus once (shared across all α values)
        corpus_embs, c_norms, c_unit, doc_ids = encode_corpus(
            corpus, backend, model, processor, device, args.batch_size,
        )

        # Baseline: cosine (α=0) + euclidean
        print("\n--- Baselines ---")
        base = evaluate(
            backend=backend, model=model, processor=processor, device=device,
            corpus=corpus, queries=queries, qrels=qrels,
            metrics=["cosine", "euclidean"],
            alpha=0.0,
            n_queries=args.n_queries, batch_size=args.batch_size,
            quiet=args.quiet,
            corpus_embs=corpus_embs, c_norms=c_norms, c_unit=c_unit, doc_ids=doc_ids,
        )

        # Sweep
        sweep_results: dict[float, dict] = {}
        for a in ALPHA_SWEEP_VALUES:
            t0 = time.time()
            print(f"\n--- α = {a} ---")
            res = evaluate(
                backend=backend, model=model, processor=processor, device=device,
                corpus=corpus, queries=queries, qrels=qrels,
                metrics=["weighted_cosine"],
                alpha=a,
                n_queries=args.n_queries, batch_size=args.batch_size,
                quiet=args.quiet,
                corpus_embs=corpus_embs, c_norms=c_norms, c_unit=c_unit, doc_ids=doc_ids,
            )
            sweep_results[a] = res["weighted_cosine"]
            n5 = res["weighted_cosine"].get("NDCG@10", 0.0)
            print(f"  α={a:<5}  NDCG@10={n5:.4f}  ({time.time()-t0:.0f}s)")

        best_a = max(sweep_results, key=lambda a: sweep_results[a].get("NDCG@10", 0.0))
        print(f"\nBest α = {best_a}  (NDCG@10={sweep_results[best_a].get('NDCG@10', 0.0):.4f})")

        # Save
        sweep_out = {
            "timestamp": timestamp, "dataset": args.dataset, "model": args.model,
            "n_queries": args.n_queries or len(queries),
            "alpha_sweep": {str(a): res for a, res in sweep_results.items()},
            "baselines": {m: base[m] for m in base},
            "best_alpha": best_a,
        }
        jpath = out_dir / f"{args.dataset}_{args.model}_alpha_sweep_{timestamp}.json"
        with open(jpath, "w") as f:
            json.dump(sweep_out, f, indent=2)
        print(f"Results → {jpath}")

        # Plot
        ppath = out_dir / f"{args.dataset}_{args.model}_alpha_sweep_{timestamp}.png"
        plot_alpha_sweep(sweep_results, args.dataset, args.model, ppath)

        return 0

    # =====================================================================
    # Branch B: standard evaluation
    # =====================================================================
    print(f"\n{'='*60}")
    print(f"BEIR/{args.dataset}  ·  {args.model}  ·  metrics={metrics}")
    print(f"{'='*60}")

    results = evaluate(
        backend=backend, model=model, processor=processor, device=device,
        corpus=corpus, queries=queries, qrels=qrels,
        metrics=metrics, alpha=args.alpha,
        n_queries=args.n_queries, batch_size=args.batch_size,
        quiet=args.quiet,
    )

    # Save
    summary = {
        "timestamp": timestamp, "dataset": args.dataset, "model": args.model,
        "n_queries": args.n_queries or len(queries),
        "alpha": args.alpha,
        "results": results,
    }
    jpath = out_dir / f"{args.dataset}_{args.model}_{timestamp}.json"
    with open(jpath, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults → {jpath}")

    # Plot
    if args.plot:
        ppath = out_dir / f"{args.dataset}_{args.model}_{timestamp}_bar.png"
        plot_metrics_comparison(results, args.dataset, args.model, ppath)

    # Summary table
    print(f"\n{'─'*60}")
    print(f"{'Metric':<22}  {'NDCG@10':>8}  {'Recall@100':>10}  {'MRR@10':>7}  {'P@10':>5}")
    print(f"{'─'*60}")
    for m in results:
        lbl = METRIC_LABELS.get(m, m)
        r = results[m]
        print(f"{lbl:<22}  {r.get('NDCG@10', 0):>8.4f}  {r.get('Recall@100', 0):>10.4f}"
              f"  {r.get('MRR@10', 0):>7.4f}  {r.get('P@10', 0):>5.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
