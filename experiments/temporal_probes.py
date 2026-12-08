"""Select temporal probes from WordNet before MultiNLI training."""

import random
import re
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np

WORDNET_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip"


def valid_wordnet_archive(path):
    try:
        with ZipFile(path) as archive:
            return "wordnet/data.noun" in archive.namelist() and archive.testzip() is None
    except (FileNotFoundError, BadZipFile):
        return False


def wordnet_corpus(data_root):
    import nltk
    from nltk.corpus import wordnet

    nltk_root = Path(data_root).resolve() / "nltk_data"
    archive = nltk_root / "corpora" / "wordnet.zip"
    if not valid_wordnet_archive(archive):
        archive.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=archive.parent, delete=False) as tmp:
            download = Path(tmp.name)
        try:
            with urllib.request.urlopen(WORDNET_URL) as src, download.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if not valid_wordnet_archive(download):
                raise ValueError("Invalid WordNet archive")
            download.replace(archive)
        finally:
            download.unlink(missing_ok=True)
    nltk.data.path.insert(0, str(nltk_root))
    wordnet.ensure_loaded()
    return wordnet


def clean_lemma(name):
    text = name.replace("_", " ").strip().lower()
    if re.fullmatch(r"[a-z][a-z -]{1,40}", text) and len(text.split()) <= 3:
        return text
    return None


def noun_pool(wordnet):
    rows = {}
    for synset in sorted(wordnet.all_synsets(pos=wordnet.NOUN), key=lambda s: s.name()):
        lemmas = synset.lemmas()
        concept = clean_lemma(lemmas[0].name()) if lemmas else None
        if concept is None or concept in rows:
            continue
        parents = synset.hypernyms() + synset.instance_hypernyms()
        if not parents:
            continue
        parent_lemmas = min(parents, key=lambda s: s.name()).lemmas()
        parent = clean_lemma(parent_lemmas[0].name()) if parent_lemmas else None
        depth = synset.max_depth()
        if parent is None or parent == concept or not 2 <= depth <= 20:
            continue
        rows[concept] = dict(concept=concept, wordnet_depth=depth,
                             semcor_count=sum(lemma.count() for lemma in lemmas))
    return list(rows.values())


def zscore(values):
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / max(values.std(ddof=1), 1e-12)


def select_probes(encoder, data_root, seed, concepts=None):
    pool = noun_pool(wordnet_corpus(data_root))
    candidates = [row for row in pool if row["wordnet_depth"] <= 5]
    reference = [row["concept"] for row in pool if row["wordnet_depth"] >= 8]
    random.Random(seed + 71).shuffle(reference)
    vectors = encoder.encode([row["concept"] for row in candidates], role="plain")
    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / np.maximum(norms[:, None], 1e-12)
    refs = encoder.encode(reference[:2048], role="plain")
    refs = refs / np.maximum(np.linalg.norm(refs, axis=1, keepdims=True), 1e-12)

    occurrence = np.zeros(len(candidates), dtype=np.int64)
    for start in range(0, len(refs), 256):
        similarities = refs[start:start + 256] @ unit.T
        nearest = np.argpartition(-similarities, 9, axis=1)[:, :10]
        np.add.at(occurrence, nearest.ravel(), 1)
    depth = [row["wordnet_depth"] for row in candidates]
    frequency = np.log1p([row["semcor_count"] for row in candidates])
    scores = (zscore(np.log(norms.clip(min=1e-12))) + zscore(np.log1p(occurrence))
              - zscore(depth) + zscore(frequency))

    if concepts is None:
        indices = np.argsort(-scores)[:32]
    else:
        by_name = {row["concept"]: i for i, row in enumerate(candidates)}
        if len(set(concepts)) != len(concepts) or len(concepts) < 2:
            raise ValueError("Expected at least two distinct probe concepts")
        indices = [by_name[name] for name in concepts]
    return [
        dict(candidates[i], selection_norm=float(norms[i]),
             semantic_k10_occurrence=int(occurrence[i]), prespecified_hub_score=float(scores[i]))
        for i in indices
    ]
