import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np

# Load model and tokenizer
model_path = './intent_classifier'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
label_encoder = np.load('./intent_classifier/label_encoder.npy', allow_pickle=True)

# Load test data (same as training split)
with open('Dataset/intents.json', 'r') as f:
    data = json.load(f)

patterns = []
tags = []
for intent in data['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])

# Encode labels
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.fit(tags)  # Fit on all tags
encoded_tags = le.transform(tags)

# For simplicity, evaluate on all data (or split properly)
# But since no separate test set, evaluate on all
from sklearn.model_selection import train_test_split

# Split data
train_texts, test_texts, train_labels, test_labels = train_test_split(patterns, encoded_tags, test_size=0.2, random_state=42)

# Tokenize
def tokenize_function(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

encodings = tokenize_function(test_texts)
input_ids = encodings['input_ids']
attention_mask = encodings['attention_mask']

# Predict
model.eval()
with torch.no_grad():
    outputs = model(input_ids, attention_mask=attention_mask)
    predictions = torch.argmax(outputs.logits, dim=-1).numpy()

# Metrics
accuracy = accuracy_score(test_labels, predictions)
precision, recall, f1, _ = precision_recall_fscore_support(test_labels, predictions, average='weighted')

print(f"Intent Classifier Evaluation:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1: {f1:.4f}")

# Save to json
metrics = {
    "model": "BERT-base-uncased (improved)",
    "accuracy": accuracy,
    "precision_weighted": precision,
    "recall_weighted": recall,
    "f1_weighted": f1,
    "num_test": len(test_texts)
}

with open('improved_classifier_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("Saved to improved_classifier_metrics.json")