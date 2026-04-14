import sys
sys.path.append('.')

import json
from pathlib import Path
import numpy as np

ad = Path("artifacts")
if (ad / "config.json").exists():
    config = json.loads((ad / "config.json").read_text(encoding="utf-8"))
    embed_model = config.get("embed_model", "all-MiniLM-L6-v2")
else:
    embed_model = "all-MiniLM-L6-v2"

# Load corpus
corpus_meta = json.loads((ad / "corpus_meta.json").read_text(encoding="utf-8"))
corpus_texts = corpus_meta["corpus_texts"]
corpus_meta_list = corpus_meta["corpus_meta"]
pattern_tags = [m["tag"] for m in corpus_meta_list]

# Load vectors
corpus_vecs = np.load(ad / "corpus_vecs.npy")

artifacts = type('Artifacts', (), {
    'corpus_texts': corpus_texts,
    'corpus_vecs': corpus_vecs,
    'corpus_meta': corpus_meta_list
})()

# Load embedder
try:
    import torch
    print("Torch available")
except ImportError:
    print("Torch not available")
    torch = None

if embed_model.startswith("microsoft/deberta") and torch:
    from transformers import AutoModel, AutoTokenizer
    embedder = {
        "type": "deberta",
        "model": AutoModel.from_pretrained(embed_model),
        "tokenizer": AutoTokenizer.from_pretrained(embed_model)
    }
    print("DeBERTa embedder loaded")
else:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(embed_model)
    print("SentenceTransformer embedder loaded")

# Set globals in backend
import backend
backend.embedder = embedder
backend.artifacts = artifacts
backend.pattern_tags = pattern_tags

from backend import retrieve_tag_and_scores

# Test
query = "I have arthritis"
tag, score, debug = retrieve_tag_and_scores(query, 5, None, None)
print(f"Query: {query}, Tag: {tag}, Score: {score}")
for d in debug:
    print(f"  {d}")

query = "thyroid problem"
tag, score, debug = retrieve_tag_and_scores(query, 5, None, None)
print(f"Query: {query}, Tag: {tag}, Score: {score}")
for d in debug:
    print(f"  {d}")

query = "headache"
tag, score, debug = retrieve_tag_and_scores(query, 5, None, None)
print(f"Query: {query}, Tag: {tag}, Score: {score}")
for d in debug:
    print(f"  {d}")