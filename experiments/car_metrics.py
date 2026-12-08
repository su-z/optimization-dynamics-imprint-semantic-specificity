"""Per-query CAR metrics using the same evaluator and ID policy as BEIR."""
from __future__ import annotations


def per_query_ndcg(
    run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> dict[str, float]:
    import pytrec_eval

    # Match EvaluateRetrieval.evaluate(ignore_identical_ids=True) without
    # modifying the caller's rankings. pytrec_eval also supplies BEIR's tie
    # ordering and linear relevance gains for ndcg_cut.
    filtered = {
        qid: {doc: score for doc, score in ranking.items() if doc != qid}
        for qid, ranking in run.items()
    }
    scores = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{k}"}).evaluate(filtered)
    return {qid: float(values[f"ndcg_cut_{k}"]) for qid, values in scores.items()}
