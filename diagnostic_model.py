"""
Deep Learning Diagnostic Model for Telemedicine
Multi-label symptom prediction using BERT
"""

from __future__ import annotations
import argparse, json, glob, os
from pathlib import Path
from typing import List, Dict

import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import joblib

SYMPTOMS = [
    "fever", "cough", "headache", "nausea",
    "fatigue", "chest pain", "shortness of breath"
]

def load_dataset(folder: str):
    texts, labels = [], []
    json_files = glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)

    for fp in json_files:
        data = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in data.get("intents", []):
            for p in it.get("patterns", []):
                texts.append(p)
                labels.append([
                    1 if s in p.lower() else 0 for s in SYMPTOMS
                ])
    return texts, labels

class SymptomDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(texts, truncation=True, padding=True, max_length=128)
        self.labels = torch.tensor(labels, dtype=torch.float)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Dataset")
    ap.add_argument("--out", default="artifacts/diagnostic_model.pkl")
    args = ap.parse_args()

    X, y = load_dataset(args.data_dir)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=len(SYMPTOMS),
        problem_type="multi_label_classification"
    )

    train_ds = SymptomDataset(Xtr, ytr, tokenizer)
    test_ds = SymptomDataset(Xte, yte, tokenizer)

    args_tr = TrainingArguments(
        output_dir="./diag",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        logging_steps=10,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=train_ds,
        eval_dataset=test_ds
    )

    trainer.train()

    preds = trainer.predict(test_ds).predictions
    preds_bin = (torch.sigmoid(torch.tensor(preds)) > 0.5).int().numpy()

    print("F1:", f1_score(yte, preds_bin, average="weighted"))

    joblib.dump((model, tokenizer, SYMPTOMS), args.out)
    print("✅ Diagnostic model saved")

if __name__ == "__main__":
    main()
