import sys
sys.path.append('.')

from pathlib import Path
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load classifier manually
classifier_path = Path("intent_classifier")
if classifier_path.exists():
    classifier = {
        "model": AutoModelForSequenceClassification.from_pretrained(str(classifier_path)),
        "tokenizer": AutoTokenizer.from_pretrained(str(classifier_path)),
        "label_encoder": np.load(str(classifier_path / "label_encoder.npy"), allow_pickle=True)
    }
else:
    classifier = None

from backend import classify_query

query = "I have a headache"
tag = classify_query(classifier, None, query)
print(f"Query: {query}, Tag: {tag}")

query = "arthritis pain"
tag = classify_query(classifier, None, query)
print(f"Query: {query}, Tag: {tag}")

query = "thyroid issues"
tag = classify_query(classifier, None, query)
print(f"Query: {query}, Tag: {tag}")

query = "hello"
tag = classify_query(classifier, None, query)
print(f"Query: {query}, Tag: {tag}")