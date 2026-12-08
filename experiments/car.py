#!/usr/bin/env python3
"""Evaluate norm weighting across TREC CAR heading depths in the judged-document pool."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

# ── Shared backends / utilities from the BEIR experiment ───────────────────
from beir_sweep import (  # noqa: E402
    ALPHA_SWEEP_VALUES,
    BACKENDS,
    METRIC_LABELS,
    METRICS,
    compute_scores_precomputed,
    encode_corpus,
)
from gpu_utils import get_free_gpu

# ── Constants ───────────────────────────────────────────────────────────────
K_VALUES = [1, 3, 5, 10, 100]
OUT_DIR = Path("outputs/car")

BEIR_EVAL_KWARGS = dict(k_values=K_VALUES)


# ── TREC CAR helpers ────────────────────────────────────────────────────────

def query_depth(query_id: str) -> int:
    """Section hierarchy depth from a TREC CAR query_id.

    "enwiki:Pantomime"                 → 1
    "enwiki:Pantomime/History"         → 2
    "enwiki:Pantomime/History/Origins" → 3
    """
    path = query_id.split(":", 1)[-1]
    path = urllib.parse.unquote(path)
    return len(path.split("/"))


def split_queries_stratified(
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    seed: int = 42,
    split_ratio: float = 0.5,
) -> tuple[list[str], list[str]]:
    """Split query IDs 50/50, stratified by depth.

    Returns (tune_qids, eval_qids).
    """
    rng = np.random.RandomState(seed)
    depth_groups: dict[int, list[str]] = defaultdict(list)
    for qid in sorted(queries):
        if qid in qrels:
            depth_groups[query_depth(qid)].append(qid)

    tune_qids: list[str] = []
    eval_qids: list[str] = []
    for depth, qids in sorted(depth_groups.items()):
        rng.shuffle(qids)
        n_tune = max(1, int(len(qids) * split_ratio))
        tune_qids.extend(qids[:n_tune])
        eval_qids.extend(qids[n_tune:])
    return tune_qids, eval_qids



def load_car(
    dataset_id: str,
    pool_only: bool,
) -> tuple[dict[str, dict], dict[str, str], dict[str, dict[str, int]]]:
    """Load TREC CAR corpus, queries, and qrels via ir_datasets.

    corpus  : {doc_id: {"text": str}}
    queries : {query_id: text}
    qrels   : {query_id: {doc_id: relevance}}
    """
    try:
        import ir_datasets
    except ImportError:
        sys.exit("❌ ir_datasets not installed. Run: pip install ir-datasets")

    print(f"Loading {dataset_id} via ir_datasets …")
    ds = ir_datasets.load(dataset_id)

    # qrels (always load fully first — needed for corpus filtering)
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for qrel in ds.qrels_iter():
        qrels[qrel.query_id][qrel.doc_id] = int(qrel.relevance)
    assert qrels, f"No qrels found in {dataset_id}"
    print(f"  qrels: {sum(len(v) for v in qrels.values()):,} judgments "
          f"over {len(qrels):,} queries")

    # queries — keep only those with judgments
    queries: dict[str, str] = {}
    for q in ds.queries_iter():
        if q.query_id in qrels:
            queries[q.query_id] = q.text
    assert queries, "No queries with qrels found"
    print(f"  queries with judgments: {len(queries):,}")

    # depth distribution
    depth_counts: dict[int, int] = defaultdict(int)
    for qid in queries:
        depth_counts[query_depth(qid)] += 1
    print(f"  depth distribution: { dict(sorted(depth_counts.items())) }")

    # corpus
    if pool_only:
        judged_ids = {doc_id for v in qrels.values() for doc_id in v}
        dataset_name = urllib.parse.quote(dataset_id, safe="")
        cache_path = Path("data") / f"car_pool_{dataset_name}.json"
        corpus = {}
        if cache_path.exists():
            print(f"  loading cached pool corpus ({cache_path}) …")
            with open(cache_path) as f:
                saved = json.load(f)
            if saved.keys() == judged_ids:
                corpus = {k: {"text": v} for k, v in saved.items()}
                print(f"  corpus (pool-only, cached): {len(corpus):,} docs")
        if not corpus:
            for doc in ds.docs_iter():
                if doc.doc_id in judged_ids:
                    corpus[doc.doc_id] = {"text": doc.text}
                if len(corpus) == len(judged_ids):
                    break
            print(f"  corpus (pool-only): {len(corpus):,} docs")
            if set(corpus) != judged_ids:
                raise ValueError(f"Missing {len(judged_ids - set(corpus))} judged documents in {dataset_id}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=cache_path.parent, delete=False) as f:
                temporary = Path(f.name)
            try:
                with temporary.open("w") as f:
                    json.dump({k: v["text"] for k, v in corpus.items()}, f)
                temporary.replace(cache_path)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"  cached to {cache_path}")
    else:
        corpus = {}
        for doc in ds.docs_iter():
            corpus[doc.doc_id] = {"text": doc.text}
        print(f"  corpus (full Wikipedia): {len(corpus):,} docs")

    assert corpus, "No corpus documents found"
    return corpus, queries, dict(qrels)


# ── Evaluation helpers ──────────────────────────────────────────────────────

def _per_query_ndcg(
    run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    qid: str,
    k: int = 10,
) -> float:
    """Compute NDCG for one query."""
    from car_metrics import per_query_ndcg

    if qid not in run or qid not in qrels:
        return 0.0
    return per_query_ndcg({qid: run[qid]}, {qid: qrels[qid]}, k).get(qid, 0.0)


def _eval_subset(
    run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    qid_subset: list[str],
) -> dict[str, float]:
    """Run BEIR evaluator on a query subset; return flattened metric dict."""
    from beir.retrieval.evaluation import EvaluateRetrieval

    sub_run   = {q: run[q]   for q in qid_subset if q in run}
    sub_qrels = {q: qrels[q] for q in qid_subset if q in qrels}
    assert sub_run,   f"No run entries for subset of {len(qid_subset)} queries"
    assert sub_qrels, f"No qrel entries for subset of {len(qid_subset)} queries"

    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, pres = evaluator.evaluate(sub_qrels, sub_run, **BEIR_EVAL_KWARGS)
    mrr = evaluator.evaluate_custom(sub_qrels, sub_run, k_values=[10], metric="mrr")

    row: dict[str, float] = {}
    for d in (ndcg, _map, recall, pres):
        for k, v in d.items():
            row[k] = float(v)
    for k, v in mrr.items():
        row[k] = float(v)
    return row


def evaluate_car(
    *,
    backend,
    model,
    processor,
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
    """Dense retrieval + depth-stratified evaluation.

    Returns
    -------
    {
      metric: {
        "overall":  {ir_metric: float, …},
        "by_depth": {"1": {ir_metric: float, …}, "2": {…}, …},
      },
      …
    }
    """
    try:
        from beir.retrieval.evaluation import EvaluateRetrieval  # noqa: F401
    except ImportError:
        sys.exit("❌ beir not installed. Run: pip install beir")

    qids = sorted(queries.keys())[:n_queries] if n_queries else sorted(queries.keys())
    nq = len(qids)

    if not quiet:
        print(f"\nEvaluating {nq}/{len(queries)} queries  |  metrics={metrics}  "
              f"|  corpus={len(corpus):,} docs")

    # Encode corpus once (reuse across calls when pre-computed)
    if corpus_embs is None:
        corpus_embs, c_norms, c_unit, doc_ids = encode_corpus(
            corpus, backend, model, processor, device, batch_size,
        )
    assert c_norms is not None and c_unit is not None and doc_ids is not None

    # Per-query retrieval
    results_by_metric: dict[str, dict] = {m: {} for m in metrics}
    t0 = time.time()

    for idx, qid in enumerate(qids):
        query_text = queries[qid]
        if backend.query_prefix:
            query_text = f"{backend.query_prefix}{query_text}"

        with torch.no_grad():
            q_emb = backend.encode_batch(
                [query_text], model, processor, device, batch_size
            )[0]

        q_norm     = float(np.linalg.norm(q_emb))
        q_unit     = q_emb / (q_norm + 1e-12)
        cos_sims   = (c_unit @ q_unit).astype(np.float32)
        q_dot_prod = (corpus_embs @ q_emb).astype(np.float32)

        for m in metrics:
            scores  = compute_scores_precomputed(
                q_norm, q_dot_prod, cos_sims, c_norms, m, alpha=alpha,
            )
            top_k   = min(len(doc_ids), 1000)
            top_idx = np.argsort(scores)[::-1][:top_k]
            results_by_metric[m][qid] = {doc_ids[i]: float(scores[i]) for i in top_idx}

        if (idx + 1) % 50 == 0 and not quiet:
            print(f"  queries {idx + 1}/{nq}  ({time.time() - t0:.0f}s)")

    # Depth groups
    depth_groups: dict[int, list[str]] = defaultdict(list)
    for qid in qids:
        depth_groups[query_depth(qid)].append(qid)

    depth_summary = dict(sorted({d: len(v) for d, v in depth_groups.items()}.items()))
    if not quiet:
        print(f"\n  query depth distribution (evaluated subset): {depth_summary}")

    # Evaluate overall + per-depth
    print("\nComputing IR metrics …")
    final: dict = {}

    for m in metrics:
        run = results_by_metric[m]

        overall = _eval_subset(run, qrels, qids)
        from car_metrics import per_query_ndcg
        query_ndcg = per_query_ndcg(run, qrels, k=10)

        by_depth: dict[str, dict] = {}
        per_query_ndcg_by_depth: dict[str, dict[str, float]] = {}
        for depth, dqids in sorted(depth_groups.items()):
            by_depth[str(depth)] = _eval_subset(run, qrels, dqids)
            # Per-query NDCG@10 for bootstrap CIs
            per_query_ndcg_by_depth[str(depth)] = {
                qid: query_ndcg[qid]
                for qid in dqids
            }

        final[m] = {
            "overall": overall,
            "by_depth": by_depth,
            "per_query_ndcg_by_depth": per_query_ndcg_by_depth,
        }

        lbl  = METRIC_LABELS.get(m, m)
        n10  = overall.get("NDCG@10", 0.0)
        r100 = overall.get("Recall@100", 0.0)
        mrr  = overall.get("MRR@10",    0.0)
        print(f"  {lbl:<22s}  NDCG@10={n10:.4f}  Recall@100={r100:.4f}  MRR@10={mrr:.4f}")

    return final


# ── Plots ────────────────────────────────────────────────────────────────────

def plot_depth_comparison(
    results: dict,
    model_name: str,
    out_path: Path,
) -> None:
    """Grouped bar chart: NDCG@10 by query depth, one bar group per metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_depths = sorted({
        int(d)
        for m_data in results.values()
        for d in m_data.get("by_depth", {})
    })
    if not all_depths:
        return

    depth_labels = [f"Depth {d}" for d in all_depths]
    metrics_list = list(results.keys())
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

    fig, ax = plt.subplots(figsize=(max(7, len(all_depths) * 2.0), 4.5))
    x     = np.arange(len(all_depths))
    n     = len(metrics_list)
    width = 0.72 / n

    for i, m in enumerate(metrics_list):
        by_depth = results[m].get("by_depth", {})
        vals = [by_depth.get(str(d), {}).get("NDCG@10", 0.0) for d in all_depths]
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, vals, width,
               label=METRIC_LABELS.get(m, m),
               color=colors[i % len(colors)], alpha=0.85)

    # Overall line per metric (dotted)
    for i, m in enumerate(metrics_list):
        ov = results[m]["overall"].get("NDCG@10", 0.0)
        ax.axhline(ov, color=colors[i % len(colors)], linewidth=1.0,
                   linestyle="--", alpha=0.55)

    ax.set_xticks(x)
    ax.set_xticklabels(depth_labels, fontsize=9)
    ax.set_ylabel("NDCG@10", fontsize=10)
    ax.set_title(
        f"TREC CAR · {model_name} · NDCG@10 by query depth\n"
        f"(dashed lines = overall average)",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Depth plot → {out_path}")


def plot_alpha_sweep_by_depth(
    sweep: dict,   # {str(alpha): {"overall": {...}, "by_depth": {"1": {...}, ...}}}
    model_name: str,
    out_path: Path,
) -> None:
    """NDCG@10 vs α: one line per depth + one bold overall line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = sorted(float(a) for a in sweep)
    all_depths = sorted({
        int(d)
        for res in sweep.values()
        for d in res.get("by_depth", {})
    })

    cmap   = plt.cm.plasma(np.linspace(0.1, 0.85, max(len(all_depths), 1)))
    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Overall (thick black)
    overall_vals = [sweep[str(a)]["overall"].get("NDCG@10", 0.0) for a in alphas]
    ax.plot(alphas, overall_vals, "k-", linewidth=2.5, label="Overall", zorder=5)

    # Per-depth lines
    for ci, d in enumerate(all_depths):
        vals = [
            sweep[str(a)]["by_depth"].get(str(d), {}).get("NDCG@10", float("nan"))
            for a in alphas
        ]
        ax.plot(alphas, vals, "o--", color=cmap[ci],
                linewidth=1.6, markersize=3, label=f"Depth {d}", alpha=0.9)

    # Mark best α for overall
    best_a = max(alphas, key=lambda a: sweep[str(a)]["overall"].get("NDCG@10", 0.0))
    best_v = sweep[str(best_a)]["overall"].get("NDCG@10", 0.0)
    ax.scatter([best_a], [best_v], s=90, color="#c0392b", zorder=6)
    ax.annotate(f"α={best_a:g}", xy=(best_a, best_v),
                xytext=(5, 5), textcoords="offset points",
                fontsize=9, color="#c0392b")

    # Cosine baseline (α=0)
    if 0.0 in alphas:
        cosine_v = sweep["0.0"]["overall"].get("NDCG@10", 0.0)
        ax.axhline(cosine_v, color="#bbbbbb", linewidth=0.9,
                   linestyle="--", label=f"cosine (α=0, {cosine_v:.4f})")

    ax.axvline(0, color="#dddddd", linewidth=0.8)
    ax.set_xlabel(r"Norm exponent $\alpha$", fontsize=10)
    ax.set_ylabel("NDCG@10", fontsize=10)
    ax.set_title(
        f"α sweep · TREC CAR · {model_name}\nnorm-weighted cosine by query depth",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.grid(linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"α-sweep depth plot → {out_path}")


def plot_depth_alpha_heatmap(
    sweep: dict,
    model_name: str,
    out_path: Path,
) -> None:
    """Heatmap: rows=depth levels, cols=α values, cells=NDCG@10."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = sorted(float(a) for a in sweep)
    all_depths = sorted({
        int(d)
        for res in sweep.values()
        for d in res.get("by_depth", {})
    })
    if not all_depths or not alphas:
        return

    grid = np.full((len(all_depths), len(alphas)), float("nan"))
    for ci, a in enumerate(alphas):
        for ri, d in enumerate(all_depths):
            grid[ri, ci] = sweep[str(a)]["by_depth"].get(str(d), {}).get("NDCG@10", float("nan"))

    fig, ax = plt.subplots(figsize=(max(10, len(alphas) * 0.55), max(3, len(all_depths) * 0.7)))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn",
                   vmin=np.nanmin(grid), vmax=np.nanmax(grid))
    plt.colorbar(im, ax=ax, label="NDCG@10")

    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:g}" for a in alphas], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(all_depths)))
    ax.set_yticklabels([f"Depth {d}" for d in all_depths], fontsize=8)
    ax.set_xlabel(r"Norm exponent $\alpha$", fontsize=10)
    ax.set_title(
        f"TREC CAR · {model_name} · NDCG@10 heatmap (depth × α)",
        fontsize=10, fontweight="bold",
    )

    # Annotate cells
    for ri in range(len(all_depths)):
        for ci in range(len(alphas)):
            v = grid[ri, ci]
            if not np.isnan(v):
                ax.text(ci, ri, f"{v:.3f}", ha="center", va="center",
                        fontsize=6, color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap → {out_path}")


# ── Summary printing ─────────────────────────────────────────────────────────

def print_summary_table(results: dict, title: str = "") -> None:
    if title:
        print(f"\n{title}")
    sep = "─" * 72
    print(f"\n{sep}")
    print(f"{'Metric':<22}  {'NDCG@10':>8}  {'Recall@100':>10}  {'MRR@10':>7}  {'MAP@100':>8}")
    print(sep)
    for m in results:
        lbl = METRIC_LABELS.get(m, m)
        ov  = results[m]["overall"]
        print(
            f"{lbl:<22}  "
            f"{ov.get('NDCG@10',    0):>8.4f}  "
            f"{ov.get('Recall@100', 0):>10.4f}  "
            f"{ov.get('MRR@10',     0):>7.4f}  "
            f"{ov.get('MAP@100',    0):>8.4f}"
        )

    # Depth breakdown (NDCG@10 only, keep width manageable)
    all_depths = sorted({
        int(d)
        for m_data in results.values()
        for d in m_data.get("by_depth", {})
    })
    if not all_depths:
        return

    print(f"\n  NDCG@10 by query depth:")
    hdr = f"  {'Metric':<22}" + "".join(f"  {'D' + str(d):>7}" for d in all_depths)
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))
    for m in results:
        lbl = METRIC_LABELS.get(m, m)
        row = f"  {lbl:<22}"
        for d in all_depths:
            v = results[m]["by_depth"].get(str(d), {}).get("NDCG@10", float("nan"))
            row += f"  {v:>7.4f}" if not np.isnan(v) else f"  {'n/a':>7}"
        print(row)




# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(
        description="TREC CAR retrieval: norm-weighted cosine + depth-stratified eval",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",    default="clip",           choices=list(BACKENDS))
    p.add_argument("--dataset",  default="car/v1.5/test200",
                   help="ir_datasets dataset id")
    p.add_argument("--metric",   default="all",
                   choices=["cosine", "dot", "euclidean", "weighted_cosine", "all"])
    p.add_argument("--alpha",    type=float, default=0.5,
                   help="Norm exponent for weighted_cosine")
    p.add_argument("--alpha-sweep",  action="store_true",
                   help="Sweep α over predefined values (weighted_cosine only)")
    p.add_argument("--run-stamp", help="Shared timestamp for this run's output files")
    p.add_argument("--sweep-split", choices=["development", "all"], default="development",
                   help="Use all queries for the paper's descriptive curves, or a development/evaluation split")
    p.add_argument("--n-queries",    type=int, default=None,
                   help="Subsample N queries for fast testing")
    p.add_argument("--batch-size",   type=int, default=64)
    p.add_argument("--full-corpus",  dest="pool_only", action="store_false", default=True,
                   help="Use all Wikipedia paragraphs as corpus (slow); "
                        "default: judged passages only (fast on CPU)")
    p.add_argument("--quiet",        action="store_true")
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA required for CAR experiment"
    device = get_free_gpu()
    print(f"[DEBUG] device={device}")
    backend = BACKENDS[args.model]
    model, processor = backend.load(device)

    corpus, queries, qrels = load_car(args.dataset, pool_only=args.pool_only)

    metrics   = METRICS if args.metric == "all" else [args.metric]
    timestamp = args.run_stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir   = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Encode corpus once — reused across all alpha values / metric combos
    corpus_embs, c_norms, c_unit, doc_ids = encode_corpus(
        corpus, backend, model, processor, device, args.batch_size,
    )

    # ── α sweep ──────────────────────────────────────────────────────────────
    if args.alpha_sweep:
        print(f"\n{'=' * 62}")
        print(f"α sweep · {args.model} · {args.dataset}")
        print(f"{'=' * 62}")

        # 50/50 split stratified by depth
        if args.sweep_split == "all":
            tune_qids = eval_qids = list(queries)
        else:
            tune_qids, eval_qids = split_queries_stratified(queries, qrels, seed=42)
        tune_queries = {qid: queries[qid] for qid in tune_qids}
        tune_qrels   = {qid: qrels[qid] for qid in tune_qids if qid in qrels}
        eval_queries = {qid: queries[qid] for qid in eval_qids}
        eval_qrels   = {qid: qrels[qid] for qid in eval_qids if qid in qrels}
        assert tune_queries and eval_queries, "Empty split"
        print(f"Split: {len(tune_qids)} tune / {len(eval_qids)} eval queries")

        # -- Sweep α on tune set --
        sweep_results: dict[str, dict] = {}
        for a in ALPHA_SWEEP_VALUES:
            print(f"\n─── α = {a} (tune) ───")
            res = evaluate_car(
                backend=backend, model=model, processor=processor, device=device,
                corpus=corpus, queries=tune_queries, qrels=tune_qrels,
                metrics=["weighted_cosine"], alpha=a,
                n_queries=None, batch_size=args.batch_size,
                quiet=args.quiet,
                corpus_embs=corpus_embs, c_norms=c_norms,
                c_unit=c_unit, doc_ids=doc_ids,
            )
            sweep_results[str(a)] = res["weighted_cosine"]
            n10 = res["weighted_cosine"]["overall"].get("NDCG@10", 0.0)
            print(f"  tune NDCG@10 = {n10:.4f}")

        best_a = max(
            sweep_results,
            key=lambda a: sweep_results[a]["overall"].get("NDCG@10", 0.0),
        )
        best_n10_tune = sweep_results[best_a]["overall"].get("NDCG@10", 0.0)
        print(f"\nBest α = {best_a}  (tune NDCG@10 = {best_n10_tune:.4f})")

        # -- Evaluate best α on eval set --
        print(f"\n─── α = {best_a} (eval) ───")
        eval_best = evaluate_car(
            backend=backend, model=model, processor=processor, device=device,
            corpus=corpus, queries=eval_queries, qrels=eval_qrels,
            metrics=["weighted_cosine"], alpha=float(best_a),
            n_queries=None, batch_size=args.batch_size,
            quiet=args.quiet,
            corpus_embs=corpus_embs, c_norms=c_norms,
            c_unit=c_unit, doc_ids=doc_ids,
        )
        eval_best_res = eval_best["weighted_cosine"]
        n10_eval = eval_best_res["overall"].get("NDCG@10", 0.0)
        print(f"  eval NDCG@10 = {n10_eval:.4f}")

        # -- Cosine baseline on eval set --
        print(f"\n─── α = 0 (eval, cosine baseline) ───")
        eval_cos = evaluate_car(
            backend=backend, model=model, processor=processor, device=device,
            corpus=corpus, queries=eval_queries, qrels=eval_qrels,
            metrics=["weighted_cosine"], alpha=0.0,
            n_queries=None, batch_size=args.batch_size,
            quiet=args.quiet,
            corpus_embs=corpus_embs, c_norms=c_norms,
            c_unit=c_unit, doc_ids=doc_ids,
        )
        eval_cos_res = eval_cos["weighted_cosine"]
        n10_cos = eval_cos_res["overall"].get("NDCG@10", 0.0)
        delta_eval = n10_eval - n10_cos
        gain_pct = (delta_eval / n10_cos * 100) if n10_cos > 0 else 0.0
        print(f"  eval cosine NDCG@10 = {n10_cos:.4f}")
        print(f"  eval gain = {delta_eval:+.4f}  ({gain_pct:+.1f}%)")

        out = {
            "sweep_partition": args.sweep_split,
            "evaluation_is_held_out": args.sweep_split == "development",
            "timestamp":  timestamp,
            "dataset":    args.dataset,
            "model":      args.model,
            "n_queries_total": len(queries),
            "n_queries_tune":  len(tune_qids),
            "n_queries_eval":  len(eval_qids),
            "pool_only":  args.pool_only,
            "alpha_sweep": sweep_results,
            "best_alpha": best_a,
            "best_alpha_eval": eval_best_res,
            "cosine_eval": eval_cos_res,
        }
        jpath = out_dir / f"car_{args.model}_alpha_sweep_{timestamp}.json"
        with open(jpath, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nResults → {jpath}")

        ppath_lines  = out_dir / f"car_{args.model}_alpha_sweep_depth_{timestamp}.png"
        ppath_heatmap = out_dir / f"car_{args.model}_alpha_heatmap_{timestamp}.png"
        plot_alpha_sweep_by_depth(sweep_results, args.model, ppath_lines)
        plot_depth_alpha_heatmap(sweep_results, args.model, ppath_heatmap)
        return 0

    # ── Standard multi-metric evaluation ─────────────────────────────────────
    print(f"\n{'=' * 62}")
    print(f"{args.dataset} · {args.model} · metrics={metrics}")
    print(f"{'=' * 62}")

    results = evaluate_car(
        backend=backend, model=model, processor=processor, device=device,
        corpus=corpus, queries=queries, qrels=qrels,
        metrics=metrics, alpha=args.alpha,
        n_queries=args.n_queries, batch_size=args.batch_size, quiet=args.quiet,
        corpus_embs=corpus_embs, c_norms=c_norms, c_unit=c_unit, doc_ids=doc_ids,
    )

    out = {
        "timestamp": timestamp,
        "dataset":   args.dataset,
        "model":     args.model,
        "pool_only": args.pool_only,
        "alpha":     args.alpha,
        "results":   results,
    }
    jpath = out_dir / f"car_{args.model}_{timestamp}.json"
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults → {jpath}")

    ppath = out_dir / f"car_{args.model}_{timestamp}_depth.png"
    plot_depth_comparison(results, args.model, ppath)

    print_summary_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
