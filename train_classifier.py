import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
import random
import nltk
from nltk.corpus import wordnet as wn

# Download NLTK data if needed
nltk.download('wordnet', quiet=True)

# Augmentation functions (similar to Medversa)
def wordnet_synonym(word: str) -> str:
    syns = wn.synsets(word)
    cand = []
    for syn in syns:
        for lemma in syn.lemmas():
            w = lemma.name().replace("_", " ")
            if w.lower() != word.lower():
                cand.append(w)
    return random.choice(cand) if cand else word

def gen_paraphrase(text: str) -> str:
    tokens = text.split()
    if len(tokens) > 3 and random.random() < 0.3:
        del tokens[random.randrange(len(tokens))]
    tokens = [wordnet_synonym(t) if random.random() < 0.3 else t for t in tokens]
    return " ".join(tokens)

# Load intents
with open('Dataset/intents.json', 'r') as f:
    data = json.load(f)

# Prepare data with augmentation
patterns = []
tags = []
for intent in data['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])
        # Add augmented patterns
        for _ in range(1):  # Generate 1 augmentation per pattern
            aug_pattern = gen_paraphrase(pattern)
            if aug_pattern != pattern:  # Avoid duplicates
                patterns.append(aug_pattern)
                tags.append(intent['tag'])

# Encode labels
le = LabelEncoder()
encoded_tags = le.fit_transform(tags)
num_labels = len(le.classes_)

# Split data
train_texts, val_texts, train_labels, val_labels = train_test_split(patterns, encoded_tags, test_size=0.2, random_state=42)

# Load model and tokenizer
model_name = "distilbert-base-uncased"  # Back to DistilBERT, as BERT may need more data

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

# Tokenize
def tokenize_function(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

train_encodings = tokenize_function(train_texts)
val_encodings = tokenize_function(val_texts)

# Create dataset
class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = IntentDataset(train_encodings, train_labels)
val_dataset = IntentDataset(val_encodings, val_labels)

# Training
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=5,  # Increased from 3 for better training
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    learning_rate=2e-5,  # Added learning rate for better convergence
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

# Save model and label encoder
model.save_pretrained('./intent_classifier')
tokenizer.save_pretrained('./intent_classifier')
np.save('./intent_classifier/label_encoder.npy', le.classes_)

print("Classifier trained and saved.")