"""
Offline evaluation: MLP baseline on TF-IDF features.

Usage:
  python eval_mlp.py --data_dir Dataset --out mlp_metrics.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
import joblib


def infer_lang_from_filename(path: str) -> str:
    name = Path(path).name.lower()
    if "marathi" in name or "mr" in name:
        return "mr"
    if "hindi" in name or "hi" in name:
        return "hi"
    if "english" in name or "en" in name:
        return "en"
    return "en"


def load_intents(folder: str) -> List[Dict[str, Any]]:
    intents_all = []
    json_files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
    for fp in json_files:
        try:
            data = json.loads(Path(fp).read_text(encoding="utf-8"))
            lang = infer_lang_from_filename(fp)
            for it in data.get("intents", []):
                it = dict(it)
                it["_lang"] = lang
                it["patterns"] = [p.strip() for p in it.get("patterns", []) if str(p).strip()]
                if it.get("tag") and it["patterns"]:
                    intents_all.append(it)
        except Exception as e:
            print(f"[WARN] {fp}: {e}")
    return intents_all


def build_dataset(intents: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    X, y = [], []
    for it in intents:
        for p in it.get("patterns", []):
            X.append(p)
            y.append(it["tag"])
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Dataset")
    ap.add_argument("--out", default="mlp_metrics.json")
    args = ap.parse_args()

    intents = load_intents(args.data_dir)
    X, y = build_dataset(intents)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    vect = TfidfVectorizer(ngram_range=(1,2), max_features=30000)
    Xtr = vect.fit_transform(X_train)
    Xte = vect.transform(X_test)

    clf = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=30, random_state=42)
    clf.fit(Xtr, y_train)
    preds = clf.predict(Xte)

    # Save model and vectorizer for app integration
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(clf, "artifacts/mlp_model.pkl")
    joblib.dump(vect, "artifacts/tfidf_vectorizer.pkl")

    acc = accuracy_score(y_test, preds)
    pr, rc, f1, _ = precision_recall_fscore_support(y_test, preds, average="weighted", zero_division=0)
    labels = sorted(set(y_train))
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()

    metrics = {
        "model": "MLPClassifier(TF-IDF)",
        "accuracy": acc,
        "precision_weighted": pr,
        "recall_weighted": rc,
        "f1_weighted": f1,
        "labels": labels,
        "confusion_matrix": cm,
        "num_test": len(y_test),
    }
    Path(args.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"✅ Wrote {args.out}")


if __name__ == "__main__":
    main()
