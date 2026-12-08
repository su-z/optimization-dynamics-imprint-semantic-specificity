"""Measure paired norm and cosine differences for matched general and specific answers."""

import argparse
import csv
import json
import re
from pathlib import Path

PAPER_PAIR_COUNT = 2000
MODELS = json.loads(Path(__file__).with_name("qa_models.json").read_text())
MIN_WORD_RATIO = 0.8
MAX_WORD_RATIO = 1.2
MIN_ANSWER_WORDS = 8
MAX_ANSWER_WORDS = 40
WORD_RE = re.compile(r"\b[\w'-]+\b")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def answer_lengths(general: str, specific: str) -> dict:
    general_words, specific_words = word_count(general), word_count(specific)
    if not all(MIN_ANSWER_WORDS <= n <= MAX_ANSWER_WORDS for n in (general_words, specific_words)):
        raise ValueError(
            f"Answers must each have {MIN_ANSWER_WORDS}–{MAX_ANSWER_WORDS} words; "
            f"observed general={general_words}, specific={specific_words}"
        )
    ratio = specific_words / general_words
    if not MIN_WORD_RATIO <= ratio <= MAX_WORD_RATIO:
        raise ValueError(
            f"Specific/general word ratio {ratio:.3f} is outside "
            f"[{MIN_WORD_RATIO}, {MAX_WORD_RATIO}]"
        )
    return {
        "general_words": general_words,
        "specific_words": specific_words,
        "specific_to_general_word_ratio": ratio,
    }


def load_pairs(path, paper_input):
    pairs = []
    seen = set()
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        ans = {a["specificity"]: a["text"].strip() for a in row["answers"]}
        if len(row["answers"]) != 2 or set(ans) != {"general", "specific"}:
            raise ValueError("Expected one general answer and one specific answer")
        query = row["query"].strip()
        if row["id"] in seen or not query:
            raise ValueError("Each query must have text and a unique id")
        answer_lengths(ans["general"], ans["specific"])
        pairs.append(dict(id=row["id"], domain=row["domain"], query=query, **ans))
        seen.add(row["id"])
    if len(pairs) < 2:
        raise ValueError("Need at least two matched pairs")
    if paper_input and len(pairs) != PAPER_PAIR_COUNT:
        raise ValueError("Expected 2,000 matched question–answer pairs")
    return pairs


def check_token_limit(tokenizer, texts, maximum, label):
    lengths = [
        len(ids)
        for ids in tokenizer(texts, add_special_tokens=True, padding=False, truncation=False)[
            "input_ids"
        ]
    ]
    if max(lengths) > maximum:
        raise ValueError(f"{label} exceeds the {maximum}-token limit")
    return lengths


def jina_transformers_compat():
    """Supply tied-weight metadata expected by this Transformers version."""
    from transformers import PreTrainedModel

    original = PreTrainedModel.mark_tied_weights_as_initialized
    if getattr(original, "_jina_compat", False):
        return

    def patched(self, loading_info):
        if not hasattr(self, "all_tied_weights_keys"):
            tied = getattr(self, "_tied_weights_keys", None)
            self.all_tied_weights_keys = tied if tied is not None else {}
        return original(self, loading_info)

    patched._jina_compat = True
    PreTrainedModel.mark_tied_weights_as_initialized = patched


def measure(model_key, spec, pairs, out):
    import numpy as np
    import torch
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoTokenizer,
        CLIPTextModelWithProjection,
    )

    name = spec["id"]
    jina = model_key == "jina"
    clip = model_key == "clip"
    if jina:
        jina_transformers_compat()
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=jina)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    max_length = 77 if clip else 512
    prefix = (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
        if model_key == "e5_mistral_7b"
        else ""
    )
    texts = {
        role: [(prefix if role == "query" else "") + r[role] for r in pairs]
        for role in ["query", "general", "specific"]
    }
    # E5-large uses the passage prefix for cosine scores only.
    if model_key == "e5_large_v2":
        texts.update(
            {
                "cos_" + role: ["passage: " + r[role] for r in pairs]
                for role in ["query", "general", "specific"]
            }
        )
    lengths = {
        key: check_token_limit(tokenizer, value, max_length, key) for key, value in texts.items()
    }
    (out / "token_lengths.json").write_text(json.dumps(lengths) + "\n")
    print(
        "TOKEN LENGTH CHECK PASSED", model_key, {k: max(v) for k, v in lengths.items()}, flush=True
    )
    if clip:
        model = CLIPTextModelWithProjection.from_pretrained(name).to("cuda").float()
    else:
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=jina)
        dtype = "float16" if model_key in ["sfr_mistral", "e5_mistral_7b"] else "float32"
        model = AutoModel.from_pretrained(
            name,
            config=cfg,
            trust_remote_code=jina,
            torch_dtype=dtype if jina else getattr(torch, dtype),
            attn_implementation="eager",
        ).to("cuda")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    last = model_key in ["qwen3", "gte_qwen2", "jina", "sfr_mistral", "e5_mistral_7b"]
    cos_last = model_key in ["jina", "sfr_mistral", "e5_mistral_7b"]
    bs = 8 if last else 32
    encoded = {}
    cos_encoded = {}
    for role, values in texts.items():
        parts = []
        cos_parts = []
        for start in range(0, len(pairs), bs):
            batch = tokenizer(
                values[start : start + bs], padding=True, truncation=False, return_tensors="pt"
            )
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.no_grad():
                result = model(**batch, return_dict=True)
                if clip:
                    z = result.text_embeds
                    cz = z
                else:
                    h = result.last_hidden_state
                    mask = batch["attention_mask"]
                    mean = (h * mask.unsqueeze(-1).to(h.dtype)).sum(1) / mask.sum(1, keepdim=True)
                    indices = mask.sum(1) - 1
                    terminal = h[torch.arange(len(h), device=h.device), indices]
                    z = terminal if last else mean
                    cz = terminal if cos_last else mean
            parts.append(z.float().cpu().numpy())
            cos_parts.append(cz.float().cpu().numpy())
            if start % 256 == 0:
                print(model_key, role, start, flush=True)
        encoded[role] = np.concatenate(parts)
        cos_encoded[role] = np.concatenate(cos_parts)
        if not np.isfinite(encoded[role]).all():
            raise ValueError(f"Non-finite embeddings for {role}")
        print("ENCODED", model_key, role, flush=True)
    if model_key == "e5_large_v2":
        cos_encoded = {
            role: cos_encoded["cos_" + role] for role in ["query", "general", "specific"]
        }
    gn = np.linalg.norm(encoded["general"], axis=1).astype(float)
    sn = np.linalg.norm(encoded["specific"], axis=1).astype(float)

    def cosine(x, y):
        x = x.astype(float)
        y = y.astype(float)
        return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))

    gc = cosine(cos_encoded["query"], cos_encoded["general"])
    sc = cosine(cos_encoded["query"], cos_encoded["specific"])
    delta = sn - gn
    rows = [
        dict(
            id=r["id"],
            domain=r["domain"],
            general_norm=gn[i],
            specific_norm=sn[i],
            delta=delta[i],
            general_cosine=gc[i],
            specific_cosine=sc[i],
            specific_norm_lower=int(delta[i] < 0),
            specific_cosine_lower=int(sc[i] < gc[i]),
        )
        for i, r in enumerate(pairs)
    ]
    with (out / "pairs.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(
        model=model_key,
        revision=getattr(model.config, "_commit_hash", None),
        n=len(pairs),
        mean_general_norm=gn.mean(),
        mean_specific_norm=sn.mean(),
        paired_t=float(np.sqrt(len(pairs)) * delta.mean() / delta.std(ddof=1))
        if delta.std(ddof=1) > 0
        else None,
        pct_norm_lower=float(100 * (delta < 0).mean()),
        pct_cosine_lower=float(100 * (sc < gc).mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--paper-input", action="store_true", help="Require 2,000 matched pairs"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qa"))
    args = parser.parse_args()
    pairs = load_pairs(args.data, args.paper_input)
    out = args.output_dir / args.model
    out.mkdir(parents=True, exist_ok=True)
    result = measure(args.model, MODELS[args.model], pairs, out)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
