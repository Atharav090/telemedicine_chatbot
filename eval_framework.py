"""
Full Framework Evaluation
"""

import json
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import asyncio
from pathlib import Path

# Ensure workspace root is on sys.path
ROOT = str(Path(__file__).resolve().parents[0])
if ROOT not in __import__('sys').path:
    __import__('sys').path.insert(0, ROOT)

from backend import lifespan, FastAPI, retrieve_tag_and_scores

async def evaluate_framework():
    async with lifespan(FastAPI()):
        # Sample test queries and expected tags
        test_cases = [
            ("hi", "greetings"),
            ("headache", "Headache"),
            ("fever", "fever"),
            ("cough", "Cough"),
            ("I have cold", "Cold"),
            ("stomach pain", "Abdominal Pain"),
            ("back pain", "Back Pain"),
            ("I feel dizzy", "Dizziness"),
            ("nausea", "Nausea"),
            ("diarrhea", "Diarrhea"),
            ("sore throat", "Sore Throat"),
            ("chest pain", "Chest Pain"),
            ("shortness of breath", "Shortness of Breath"),
            ("rash", "Rash"),
            ("bruise", "Bruises"),
            ("cut", "Cuts"),
            ("burn", "Burn"),
            ("sprain", "Sprain"),
            ("fracture", "Fracture"),
            ("allergy", "Allergies"),
        ]
        
        predictions = []
        true_labels = []
        
        for query, true_tag in test_cases:
            tag, score, debug = retrieve_tag_and_scores(query=query, k=3, clf=None, vect=None)
            predictions.append(tag)
            true_labels.append(true_tag)
        
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions, average='weighted')
        precision = precision_score(true_labels, predictions, average='weighted')
        recall = recall_score(true_labels, predictions, average='weighted')
        
        metrics = {
            "accuracy": accuracy,
            "f1_weighted": f1,
            "precision_weighted": precision,
            "recall_weighted": recall,
            "test_cases": len(test_cases)
        }
        
        with open('framework_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"Framework Evaluation: Accuracy={accuracy:.2f}, F1={f1:.2f}, Precision={precision:.2f}, Recall={recall:.2f}")
        print("Saved to framework_metrics.json")

if __name__ == "__main__":
    asyncio.run(evaluate_framework())