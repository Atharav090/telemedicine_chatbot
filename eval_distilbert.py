"""
FAST Zero-shot baseline using Sentence Embeddings
(Replaces NLI zero-shot for CPU feasibility)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import List, Dict

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sentence_transformers import SentenceTransformer, util


def load_intents(folder: str):
    texts, labels = [], []
    json_files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)

    for fp in json_files:
        data = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in data.get("intents", []):
            tag = it.get("tag")
            for p in it.get("patterns", []):
                texts.append(p.strip())
                labels.append(tag)

    return texts, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Dataset")
    ap.add_argument("--out", default="distilbert_metrics.json")
    ap.add_argument(
        "--embed_model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = ap.parse_args()

    X, y = load_intents(args.data_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    labels = sorted(set(y_train))

    print("🔄 Loading embedding model...")
    model = SentenceTransformer(args.embed_model)

    print("🔄 Encoding label descriptions...")
    label_texts = [f"This query is about {l}" for l in labels]
    label_embs = model.encode(label_texts, normalize_embeddings=True)

    print("🔄 Encoding test samples...")
    test_embs = model.encode(X_test, normalize_embeddings=True)

    preds = []
    for emb in test_embs:
        sims = util.cos_sim(emb, label_embs)[0]
        preds.append(labels[int(np.argmax(sims))])

    acc = accuracy_score(y_test, preds)
    pr, rc, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()

    metrics = {
        "model": args.embed_model,
        "method": "Embedding-based zero-shot classification",
        "accuracy": acc,
        "precision_weighted": pr,
        "recall_weighted": rc,
        "f1_weighted": f1,
        "num_test": len(y_test),
        "labels": labels,
        "confusion_matrix": cm,
    }

    Path(args.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n✅ Done in seconds. Results saved to {args.out}")


if __name__ == "__main__":
    main()
