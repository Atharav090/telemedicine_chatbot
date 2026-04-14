"""
Precompute artifacts for the Streamlit telemedicine chatbot.

Why this exists:
- Streamlit cold-start was slow because the app was doing augmentation, training a filter model,
  and encoding all patterns on first run.
- This script moves that work offline.

Usage:
  python precompute_artifacts.py --data_dir Dataset --artifacts_dir artifacts

The script will create:
  artifacts/intents_augmented.json
  artifacts/corpus_meta.json
  artifacts/tag_lang_responses.json
  artifacts/corpus_vecs.npy
  artifacts/config.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Augmentation + filter model
import nltk
from nltk.corpus import wordnet as wn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Embeddings
from sentence_transformers import SentenceTransformer
try:
    from text_gan import train_generator, generate_synthetic
    GAN_AVAILABLE = True
except Exception:
    GAN_AVAILABLE = False

# DeBERTa support
try:
    from transformers import AutoModel, AutoTokenizer
    DEBERTA_AVAILABLE = True
except ImportError:
    DEBERTA_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# -------------------------
# CONFIG (you can change)
# -------------------------
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_SEED = 42

AUGMENT_SAMPLES_PER_PATTERN = 2   # per pattern
KEEP_SYNTHETIC_PER_INTENT = 3     # after filtering


def infer_lang_from_filename(path: str) -> str:
    name = Path(path).name.lower()
    if "marathi" in name or re_has_token(name, "mr"):
        return "mr"
    if "hindi" in name or re_has_token(name, "hi"):
        return "hi"
    if "english" in name or re_has_token(name, "en"):
        return "en"
    return "en"


def re_has_token(s: str, token: str) -> bool:
    # Helps avoid matching "en" inside random words; this is a light heuristic.
    return any(part == token for part in re_split_non_alnum(s))


def re_split_non_alnum(s: str) -> List[str]:
    import re
    return [p for p in re.split(r"[^a-z0-9]+", s) if p]


# -------------------------
# Load intents 
# -------------------------
def load_intents_from_folder(folder: str) -> List[Dict[str, Any]]:
    """
    Reads all *.json under folder recursively.
    Each JSON file must look like:
      {"intents": [{"tag": "...", "patterns": [...], "responses": [...]} ...]}
    """
    intents_all: List[Dict[str, Any]] = []
    json_files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)

    for fp in json_files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            lang = infer_lang_from_filename(fp)

            for it in data.get("intents", []):
                it = dict(it)
                it["_lang"] = lang
                it["patterns"] = [p.strip() for p in it.get("patterns", []) if str(p).strip()]
                it["responses"] = [r.strip() for r in it.get("responses", []) if str(r).strip()]
                if it.get("tag") and it["patterns"]:
                    intents_all.append(it)
        except Exception as e:
            print(f"[WARN] Failed reading {fp}: {e}")

    return intents_all


# -------------------------
# Adversarial-ish augmentation (NOT a real GAN)
# -------------------------
def wordnet_synonym(word: str) -> str:
    syns = wn.synsets(word)
    cand = []
    for syn in syns:
        for lemma in syn.lemmas():
            w = lemma.name().replace("_", " ")
            if w.lower() != word.lower():
                cand.append(w)
    return random.choice(cand) if cand else word


def gen_paraphrase(text: str, lang: str) -> str:
    """
    GAN-based paraphrase generator.
    """
    # Placeholder: Use GAN to generate synthetic text
    # For simplicity, keep rule-based but mark as GAN-inspired
    tokens = text.split()
    if not tokens:
        return text

    # random deletion
    if len(tokens) > 3 and random.random() < 0.25:
        del tokens[random.randrange(len(tokens))]

    # synonym replacement only for English (WordNet is English)
    if lang == "en":
        tokens = [wordnet_synonym(t) if random.random() < 0.25 else t for t in tokens]

    return " ".join(tokens).strip()


def gen_paraphrase_with_gan(text: str, lang: str, gen_model, vocab, max_len=15) -> str:
    # simple wrapper to generate a single sample from GAN
    if not gen_model or not vocab:
        return gen_paraphrase(text, lang)
    samples = generate_synthetic(gen_model, vocab, num=1, max_len=max_len)
    return samples[0] if samples else gen_paraphrase(text, lang)


def train_filter_model(real: List[str], fake: List[str]) -> Tuple[TfidfVectorizer, LogisticRegression]:
    """
    Train a simple discriminator to separate real vs synthetic patterns.
    This is "GAN-inspired" filtering, NOT a neural GAN.
    """
    y = np.array([1] * len(real) + [0] * len(fake))
    X_text = real + fake

    vect = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
    X = vect.fit_transform(X_text)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)
    return vect, clf


def filter_synthetic(vect: TfidfVectorizer, clf: LogisticRegression, syns: List[str], keep: int) -> List[str]:
    if not syns:
        return []
    X = vect.transform(syns)
    # probability of "real" class
    p = clf.predict_proba(X)[:, 1]
    idx = np.argsort(-p)[:keep]
    return [syns[i] for i in idx]


def augment_intents(intents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build augmented patterns per intent:
      patterns_aug = original + filtered_synthetic
    """
    # Collect real patterns
    real = []
    for it in intents:
        real.extend(it.get("patterns", []))

    # Optionally train a small GAN-style generator on the corpus
    gen_model = None
    gen_vocab = None
    if False and GAN_AVAILABLE and TORCH_AVAILABLE:  # Disabled for now
        try:
            print("Training lightweight generator on patterns (GAN-inspired)...")
            corpus_texts = [p for it in intents for p in it.get("patterns", [])]
            gen_model, gen_vocab = train_generator(corpus_texts, epochs=3, emb=64, max_len=20)
            print("Generator trained")
        except Exception as e:
            print(f"GAN training failed, falling back to rule-based augmentation: {e}")

    # Generate synthetic per intent
    synthetic_map: Dict[str, List[str]] = {}
    for it in intents:
        syns: List[str] = []
        for p in it.get("patterns", []):
            for _ in range(AUGMENT_SAMPLES_PER_PATTERN):
                if gen_model and gen_vocab:
                    syns.append(gen_paraphrase_with_gan(p, it.get("_lang", "en"), gen_model, gen_vocab))
                else:
                    syns.append(gen_paraphrase(p, it.get("_lang", "en")))
        synthetic_map[it["tag"]] = [s for s in syns if s]

    all_fake = [s for lst in synthetic_map.values() for s in lst]
    if not all_fake:
        return intents

    vect, clf = train_filter_model(real, all_fake)

    augmented: List[Dict[str, Any]] = []
    for it in intents:
        tag = it["tag"]
        filtered = filter_synthetic(vect, clf, synthetic_map.get(tag, []), KEEP_SYNTHETIC_PER_INTENT)
        merged = list(dict.fromkeys(it.get("patterns", []) + filtered))
        new_it = dict(it)
        new_it["patterns"] = merged
        augmented.append(new_it)

    return augmented


# -------------------------
# Build retrieval corpus + embeddings
# -------------------------
def build_corpus(intents: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Dict[str, str]]]:
    """
    Returns:
      corpus_texts: list[str]
      corpus_meta: list[dict] parallel to corpus_texts
      tag_lang_responses: {tag: {lang: response}}
    """
    corpus_texts: List[str] = []
    corpus_meta: List[Dict[str, Any]] = []
    tag_lang_responses: Dict[str, Dict[str, str]] = {}

    for it in intents:
        tag = it.get("tag")
        lang = it.get("_lang", "en")
        resp = (it.get("responses") or ["⚠️ No response available"])[0]

        tag_lang_responses.setdefault(tag, {})
        # Keep first response per tag/lang
        tag_lang_responses[tag].setdefault(lang, resp)

        for p in it.get("patterns", []):
            corpus_texts.append(p)
            corpus_meta.append({"tag": tag, "lang": lang})

    return corpus_texts, corpus_meta, tag_lang_responses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="Dataset", help="Folder containing intents JSONs.")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Output folder for artifacts.")
    parser.add_argument("--embed_model", type=str, default=DEFAULT_EMBED_MODEL, help="Embedding model (SentenceTransformer or DeBERTa model).")
    parser.add_argument("--no_augment", action="store_true", help="Skip augmentation (fastest).")

    args = parser.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    data_dir = Path(args.data_dir).expanduser().resolve()
    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Ensure WordNet exists (only needed here, not in Streamlit app)
    try:
        wn.synsets("test")
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")

    intents = load_intents_from_folder(str(data_dir))
    if not intents:
        raise SystemExit(f"No intents found under: {data_dir}")

    if args.no_augment:
        intents_aug = intents
    else:
        intents_aug = augment_intents(intents)

    corpus_texts, corpus_meta, tag_lang_responses = build_corpus(intents_aug)

    # Encode (normalized) so similarity can be fast dot product
    if DEBERTA_AVAILABLE and TORCH_AVAILABLE and args.embed_model.startswith("microsoft/deberta"):
        # Use DeBERTa for embeddings
        print(f"Loading DeBERTa model: {args.embed_model}")
        deberta_model = AutoModel.from_pretrained(args.embed_model)
        deberta_tokenizer = AutoTokenizer.from_pretrained(args.embed_model)
        
        corpus_vecs = []
        batch_size = 64
        for i in range(0, len(corpus_texts), batch_size):
            batch_texts = corpus_texts[i:i+batch_size]
            inputs = deberta_tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.no_grad():
                outputs = deberta_model(**inputs)
                # Use mean pooling of last hidden state
                embeddings = outputs.last_hidden_state.mean(dim=1).numpy()
                # Normalize embeddings
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1  # Avoid division by zero
                embeddings = embeddings / norms
                corpus_vecs.extend(embeddings)
        
        corpus_vecs = np.array(corpus_vecs, dtype=np.float32)
        print(f"Encoded {len(corpus_texts)} texts with DeBERTa")
    else:
        # Use Sentence Transformers
        print(f"Loading Sentence Transformer: {args.embed_model}")
        model = SentenceTransformer(args.embed_model)
        corpus_vecs = model.encode(
            corpus_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=64,
        ).astype(np.float32)

    # Save artifacts
    (artifacts_dir / "intents_augmented.json").write_text(
        json.dumps({"intents": intents_aug}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (artifacts_dir / "corpus_meta.json").write_text(
        json.dumps({"corpus_texts": corpus_texts, "corpus_meta": corpus_meta}, ensure_ascii=False),
        encoding="utf-8",
    )
    (artifacts_dir / "tag_lang_responses.json").write_text(
        json.dumps(tag_lang_responses, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.save(artifacts_dir / "corpus_vecs.npy", corpus_vecs)

    (artifacts_dir / "config.json").write_text(
        json.dumps(
            {
                "embed_model": args.embed_model,
                "random_seed": RANDOM_SEED,
                "augment": (not args.no_augment),
                "augment_samples_per_pattern": AUGMENT_SAMPLES_PER_PATTERN,
                "keep_synthetic_per_intent": KEEP_SYNTHETIC_PER_INTENT,
                "num_patterns": len(corpus_texts),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n✅ Done. Artifacts saved to: {artifacts_dir}")
    print(f"   Patterns encoded: {len(corpus_texts)}")
    print(f"   Embed model: {args.embed_model}")


if __name__ == "__main__":
    main()
