"""Select document norm exponents on development queries and evaluate on held-out queries."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from retrieval_stats import (
    ALPHAS,
    SEED,
    query_metric_matrix,
    read_jsonl,
    select_and_evaluate,
    stratified_split,
)


def read_collection(root):
    corpus = read_jsonl(root / "corpus.jsonl")
    doc_ids = [str(row["_id"]) for row in corpus]
    docs = [
        " ".join(x for x in (row.get("title", "").strip(), row["text"].strip()) if x)
        for row in corpus
    ]
    relevant = defaultdict(dict)
    with (root / "qrels/test.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            score = int(row["score"])
            if score not in (0, 1):
                raise ValueError("This protocol expects binary judgments")
            if score:
                relevant[row["query-id"]][row["corpus-id"]] = score
    queries = [row for row in read_jsonl(root / "queries.jsonl") if str(row["_id"]) in relevant]
    return doc_ids, docs, queries, relevant


def trec_matrix(cosine, norms, doc_ids, query_ids, relevant):
    """Let trec_eval order exact ties, including ties at the rank-10 cutoff."""
    import pytrec_eval

    evaluator = pytrec_eval.RelevanceEvaluator(dict(relevant), {"ndcg_cut.10"})
    matrix = np.empty((len(ALPHAS), len(query_ids)))
    for i, alpha in enumerate(ALPHAS):
        weights = np.exp(alpha * np.log(norms.clip(min=1e-12))).astype(np.float32)
        rankings = {}
        for qid, row in zip(query_ids, cosine):
            scores = row * weights
            cutoff = np.partition(scores, -10)[-10]
            rankings[qid] = {doc_ids[j]: float(scores[j]) for j in np.flatnonzero(scores >= cutoff)}
        metrics = evaluator.evaluate(rankings)
        matrix[i] = [metrics[qid]["ndcg_cut_10"] for qid in query_ids]
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["clip_b32", "minilm_l12"])
    parser.add_argument(
        "--dataset", required=True, choices=["arguana", "fiqa", "scifact", "scidocs"]
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/beir"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/heldout"))
    args = parser.parse_args()
    from beir_sweep import load_beir
    from measurement import Encoder, set_seed

    root = args.data_root / args.dataset
    if not root.exists():
        load_beir(args.dataset, args.data_root)
    ids, texts, queries, rels = read_collection(root)
    qids = [str(q["_id"]) for q in queries]
    set_seed(SEED)
    encoder = Encoder.load(args.model)
    docs = encoder.encode(texts, role="doc")
    query = encoder.encode([q["text"] for q in queries], role="query")
    dn = np.linalg.norm(docs, axis=1).astype(np.float64)
    qn = np.linalg.norm(query, axis=1).astype(np.float64)
    cosine = (
        (query / qn[:, None].clip(min=1e-12)) @ (docs / dn[:, None].clip(min=1e-12)).T
    ).astype(np.float32)
    index = {doc: i for i, doc in enumerate(ids)}
    if args.dataset == "scifact":
        matrix = query_metric_matrix(cosine, dn, [{index[d] for d in rels[qid]} for qid in qids])
    else:
        for i, qid in enumerate(qids):
            if qid in index:
                cosine[i, index[qid]] = -np.inf
        matrix = trec_matrix(cosine, dn, ids, qids, rels)
    splits = []
    for seed in range(SEED, SEED + 20):
        dev, test = stratified_split(qids, [min(3, len(rels[qid])) for qid in qids], seed)
        result = select_and_evaluate(matrix, dev, test, seed=seed)
        splits.append(
            dict(
                seed=seed,
                dev_query_ids=[qids[i] for i in dev],
                test_query_ids=[qids[i] for i in test],
                native_norm=result,
            )
        )
    out = args.output_dir / f"{args.dataset}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "query_metrics.npz", ndcg=matrix, alphas=ALPHAS)
    (out / "results.json").write_text(
        json.dumps(
            dict(
                dataset=args.dataset,
                model=args.model,
                revision=encoder.model_revision,
                splits=splits,
            ),
            allow_nan=False,
        )
        + "\n"
    )
    print(splits[0]["native_norm"]["paired_vs_cosine"])


if __name__ == "__main__":
    main()
