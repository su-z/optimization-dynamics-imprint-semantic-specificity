"""Generate and judge the length-matched triples for the answer-specificity experiment."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
from urllib.request import Request, urlopen

from qa import (
    MAX_ANSWER_WORDS,
    MAX_WORD_RATIO,
    MIN_ANSWER_WORDS,
    MIN_WORD_RATIO,
    PAPER_PAIR_COUNT,
    answer_lengths,
)

BATCH_SIZE = 8

SYSTEM_PROMPT = f"""
You generate retrieval-calibration data. Each item must contain a natural
question and two answers that are both relevant and correct and answer the
same question directly. One answer is general; the other is more specific and
adds concrete, useful information. The specific answer must entail the general
answer, but the general answer must not entail the specific answer.
Aim for the same word count in both answers. Each answer must contain
{MIN_ANSWER_WORDS} to {MAX_ANSWER_WORDS} words; the specific/general word-count
ratio must be between {MIN_WORD_RATIO} and {MAX_WORD_RATIO}, inclusive.
Greater specificity must come from more precise information within the same
length budget. Do not pad the general answer, repeat phrases, or make either
answer needlessly vague or verbose. Both answers will be encoded once.
""".strip()

JUDGE_SYSTEM_PROMPT = f"""
You are a strict dataset judge. Accept a candidate only if both answers correctly
answer the query and both deserve a relevant label. The specific answer must
add concrete useful information, entail the general answer, and not be entailed
by it. Reject incorrect, contradictory, padded, or repetitive answers. Do not
reward length or assume that the intended answer labels are correct.
The word-count ratio is checked by code: specific/general is
{MIN_WORD_RATIO} to {MAX_WORD_RATIO}, and each answer has
{MIN_ANSWER_WORDS} to {MAX_ANSWER_WORDS} words.
""".strip()

DOMAINS = (
    "medicine",
    "law",
    "biology",
    "chemistry",
    "physics",
    "computer systems",
    "machine learning",
    "mathematics",
    "statistics",
    "number theory",
    "economics",
    "finance",
    "history",
    "geography",
    "public policy",
    "engineering",
    "climate science",
    "astronomy",
)


DIVERSITY_AXES = (
    "mechanism",
    "definition",
    "cause",
    "diagnosis",
    "comparison",
    "procedure",
    "risk factor",
    "measurement",
    "historical consequence",
    "design tradeoff",
    "policy effect",
    "mathematical condition",
    "failure mode",
    "empirical signature",
    "component function",
    "operational constraint",
)


def generation_prompt(
    batch_size: int,
    start_id: int,
    run_nonce: str,
    recent_queries: list[str],
    recent_shared_facts: list[str],
    requested_domains: list[str],
) -> str:
    axis = DIVERSITY_AXES[(start_id // BATCH_SIZE) % len(DIVERSITY_AXES)]
    assignments = dict(zip(range(start_id, start_id + batch_size), requested_domains))
    forbidden_queries = json.dumps(recent_queries, ensure_ascii=False, indent=2)
    forbidden_facts = json.dumps(recent_shared_facts, ensure_ascii=False, indent=2)
    example = {
        "items": [
            {
                "candidate_id": start_id,
                "domain": requested_domains[0],
                "query": "<question>",
                "answer_general": "<general answer>",
                "answer_specific": "<specific answer>",
                "shared_fact": "<shared fact>",
                "specific_extra_fact": "<additional concrete fact>",
            }
        ]
    }
    return f"""
Return JSON with exactly one key, "items".
"items" must be an array of exactly {batch_size} objects.

Use candidate_id values from {start_id} to {start_id + batch_size - 1}.
Use exactly these candidate_id-to-domain assignments: {json.dumps(assignments)}.
Run nonce: {run_nonce}.
This batch's diversity axis: {axis}.

Each object must have exactly these keys:
  candidate_id, domain, query, answer_general, answer_specific, shared_fact,
  specific_extra_fact

Example JSON shape (replace placeholders and include all assigned items):
{json.dumps(example, ensure_ascii=False)}

Rules:
  - query: one answerable question.
  - answer_general: correct, relevant, high-level, and directly answers the query.
  - answer_specific: correct, relevant, more informative, and concrete.
  - Aim for equal word counts. Each answer must have {MIN_ANSWER_WORDS} to
    {MAX_ANSWER_WORDS} words, with specific/general ratio between
    {MIN_WORD_RATIO} and {MAX_WORD_RATIO}. Do not use filler or repetition.
  - shared_fact: the fact that makes both answers relevant.
  - specific_extra_fact: a fact present in answer_specific but absent from
    answer_general.
  - Do not use dates after 2025.
  - Do not ask for opinions, taste, personal preference, or private facts.
  - Do not make the general answer factually incorrect; omitting details is expected and intended.
  - Do not repeat any query, template, topic, named entity, or answer phrasing
    used in the forbidden recent queries below.
  - Do not generate answers whose shared_fact overlaps with any entry in the
    forbidden shared facts below — pick a different entity, mechanism, or claim.
  - Within this batch, every query must use a different surface form and subject.

Forbidden recent queries:
{forbidden_queries}

Forbidden shared facts (do not generate answers about these):
{forbidden_facts}
""".strip()


def judge_prompt(candidates: list[dict]) -> str:
    # Judge the answers, without the generator's claimed supporting facts.
    judge_inputs = [
        {
            k: item[k]
            for k in ("candidate_id", "query", "answer_general", "answer_specific")
        }
        for item in candidates
    ]
    example = {
        "judgments": [
            {
                "candidate_id": candidates[0]["candidate_id"],
                "accept": True,
                "both_relevant": True,
                "same_relevance_label": True,
                "specific_entails_general": True,
                "general_entails_specific": False,
                "specific_adds_concrete_information": True,
                "no_contradiction": True,
                "reason": "<explain the decision>",
            }
        ]
    }
    return f"""
Return JSON with exactly one key, "judgments".
"judgments" must be an array with one object for every candidate below.

Each judgment object must have exactly these keys:
  candidate_id, accept, both_relevant, same_relevance_label,
  specific_entails_general, general_entails_specific,
  specific_adds_concrete_information, no_contradiction, reason

Example JSON shape (set each boolean from your assessment, not this example):
{json.dumps(example, ensure_ascii=False)}

Set accept to true only when both answers are correct and all of these hold:
  both_relevant is true,
  same_relevance_label is true,
  specific_entails_general is true,
  general_entails_specific is false,
  specific_adds_concrete_information is true,
  no_contradiction is true.
Otherwise set accept to false and explain the rejection in reason. In
particular, an incorrect answer must be rejected even if it is relevant and
the entailment relationship holds.

Candidates:
{json.dumps(judge_inputs, ensure_ascii=False, indent=2)}
""".strip()


def domain_quotas(target: int) -> dict[str, int]:
    base, extra = divmod(target, len(DOMAINS))
    return {domain: base + (i < extra) for i, domain in enumerate(DOMAINS)}


def next_domains(counts: Counter, quotas: dict[str, int], size: int) -> list[str]:
    reserved = counts.copy()
    requested = []
    for _ in range(size):
        available = [d for d in DOMAINS if reserved[d] < quotas[d]]
        if not available:
            break
        domain = min(available, key=lambda d: reserved[d])
        requested.append(domain)
        reserved[domain] += 1
    return requested


def complete(model, api_key, system, prompt):
    payload = {
        "model": model,
        "temperature": 0.65,
        "max_tokens": 8192,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    request = Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urlopen(request, timeout=660) as response:
        choice = json.load(response)["choices"][0]
    if choice["finish_reason"] != "stop":
        return {}
    return json.loads(choice["message"]["content"])


def keys(item):
    def normalize(text):
        return re.sub(r"[\W_]+", " ", text.casefold()).strip()

    return (
        normalize(item["query"]),
        (normalize(item["answer_general"]), normalize(item["answer_specific"])),
        normalize(item["shared_fact"]),
    )


def candidates(items, start, domains, seen):
    batch = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        cid = item.get("candidate_id")
        if (
            type(cid) is not int
            or not start <= cid < start + len(domains)
            or cid in batch
        ):
            continue
        if item.get("domain") != domains[cid - start]:
            continue
        fields = (
            "query",
            "answer_general",
            "answer_specific",
            "shared_fact",
            "specific_extra_fact",
        )
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in fields):
            continue
        if (
            not item["query"].strip().endswith("?")
            or item["answer_general"] == item["answer_specific"]
        ):
            continue
        try:
            answer_lengths(item["answer_general"], item["answer_specific"])
        except ValueError:
            continue
        if any(key in index for key, index in zip(keys(item), seen)):
            continue
        batch[cid] = item
    return batch


def generate(stream, target, model, api_key):
    stream.seek(0)
    counts = Counter()
    seen = (set(), set(), set())
    recent_queries, recent_facts = [], []
    quotas = domain_quotas(target)
    accepted = 0
    for line in stream:
        row = json.loads(line)
        if row.get("generator_model") != model or row.get("id") != accepted:
            raise ValueError("Existing output does not match this generation run")
        counts[row["domain"]] += 1
        general, specific = row["answers"]
        item = dict(
            row, answer_general=general["text"], answer_specific=specific["text"]
        )
        for key, index in zip(keys(item), seen):
            index.add(key)
        accepted += 1
    if any(n > quotas.get(d, 0) for d, n in counts.items()):
        raise ValueError("Existing output exceeds the requested domain quotas")

    nonce = secrets.token_hex(8)
    start = accepted
    for _ in range(24 * ((target - accepted + BATCH_SIZE - 1) // BATCH_SIZE)):
        domains = next_domains(counts, quotas, BATCH_SIZE)
        prompt = generation_prompt(
            len(domains),
            start,
            nonce,
            recent_queries[-48:],
            recent_facts[-100:],
            domains,
        )
        items = complete(model, api_key, SYSTEM_PROMPT, prompt).get("items", [])
        batch = candidates(items, start, domains, seen)
        start += len(domains)
        if not batch:
            continue
        judgments = complete(
            model, api_key, JUDGE_SYSTEM_PROMPT, judge_prompt(list(batch.values()))
        )
        for judgment in judgments.get("judgments", []):
            if (
                not isinstance(judgment, dict)
                or type(judgment.get("candidate_id")) is not int
            ):
                continue
            item = batch.pop(judgment["candidate_id"], None)
            required = (
                "accept",
                "both_relevant",
                "same_relevance_label",
                "specific_entails_general",
                "specific_adds_concrete_information",
                "no_contradiction",
            )
            if not item or not all(judgment.get(k) is True for k in required):
                continue
            if judgment.get("general_entails_specific") is not False:
                continue
            item_keys = keys(item)
            if any(key in index for key, index in zip(item_keys, seen)):
                continue
            row = {
                "id": accepted,
                "domain": item["domain"],
                "query": item["query"],
                "answers": [
                    {"specificity": label, "text": item[f"answer_{label}"]}
                    for label in ("general", "specific")
                ],
                "shared_fact": item["shared_fact"],
                "generator_model": model,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            for key, index in zip(item_keys, seen):
                index.add(key)
            counts[item["domain"]] += 1
            recent_queries.append(item["query"])
            recent_facts.append(item["shared_fact"])
            accepted += 1
        print(f"{accepted}/{target} triples accepted", flush=True)
        if accepted == target:
            return
    if accepted < target:
        raise RuntimeError(
            "Attempt limit reached. Run again to resume from saved triples."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/qa.jsonl"))
    parser.add_argument(
        "--model", default="deepseek-flash", help="DeepSeek API model for both passes"
    )
    args = parser.parse_args()
    api_key = os.environ.get("QA_API_KEY")
    if not api_key:
        parser.error("Set QA_API_KEY to your DeepSeek API key")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(stream, PAPER_PAIR_COUNT, args.model, api_key)
