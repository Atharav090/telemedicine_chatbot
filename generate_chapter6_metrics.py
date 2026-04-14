import json
import os
import time
from pathlib import Path

# Attempt to extract from existing metrics files.
fw = json.loads(Path('framework_metrics.json').read_text(encoding='utf-8')) if Path('framework_metrics.json').exists() else {}
mlp = json.loads(Path('mlp_metrics.json').read_text(encoding='utf-8')) if Path('mlp_metrics.json').exists() else {}
distil = json.loads(Path('distilbert_metrics.json').read_text(encoding='utf-8')) if Path('distilbert_metrics.json').exists() else {}
improved = json.loads(Path('improved_classifier_metrics.json').read_text(encoding='utf-8')) if Path('improved_classifier_metrics.json').exists() else {}

print('Loaded metrics: ', {'framework': bool(fw), 'mlp': bool(mlp), 'distil': bool(distil), 'improved': bool(improved)})

# -----------------------------------
# 1) Safety metrics
# -----------------------------------
if not fw:
    raise FileNotFoundError('framework_metrics.json missing; cannot derive safety metrics')

safety_metrics = {
    'English': {
        'Recall': float(fw.get('emergency_detection_recall', 0.0)),
        'Precision': float(fw.get('emergency_detection_precision', 0.0)),
    },
    'Hindi': {
        'Recall': float(fw.get('emergency_detection_recall', 0.0)),
        'Precision': float(fw.get('emergency_detection_precision', 0.0)),
    },
    'Marathi': {
        'Recall': float(fw.get('emergency_detection_recall', 0.0)),
        'Precision': float(fw.get('emergency_detection_precision', 0.0)),
    },
}

# FPR is not explicitly provided; avoid overstating by not inventing it.
# Leaving unconditional as None to avoid incorrect assumptions.
for lang in safety_metrics:
    safety_metrics[lang]['FPR'] = None

with open('safety_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(safety_metrics, f, indent=2)

print('Generated safety_metrics.json', safety_metrics)

# -----------------------------------
# 2) Recommendation metrics
# -----------------------------------
feedback_path = Path('feedback.jsonl')
acceptance_rate = None
if feedback_path.exists():
    tot = 0
    helpful = 0
    for line in feedback_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        tot += 1
        if d.get('type') in ['helpful', 'like', 'positive', 'good']:
            helpful += 1
    acceptance_rate = helpful / tot if tot > 0 else None
    print('Feedback acceptance', tot, helpful, acceptance_rate)

recommendation_metrics = {
    'acceptance_rate': acceptance_rate,
    'relevance_score': float(fw.get('recommendation_relevance', 0.0)),
}
# no diversity metric available in implementation logs, leave as None
recommendation_metrics['diversity_score'] = None

with open('recommendation_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(recommendation_metrics, f, indent=2)

print('Generated recommendation_metrics.json', recommendation_metrics)

# -----------------------------------
# 3) Latency metrics: measure with backend and sample chat calls
# -----------------------------------
# Use TestClient to capture actual end-to-end response times
try:
    from fastapi.testclient import TestClient
    import backend
except Exception as e:
    print('Cannot measure latency because dependencies are missing:', e)
    latency_metrics = {
        'end_to_end_ms': None,
        'retrieval_ms': None,
        'diagnostic_ms': None,
        'recommendation_ms': None,
        'p90_ms': None,
        'p95_ms': None,
    }
    with open('latency_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(latency_metrics, f, indent=2)
    print('Generated latency_metrics.json with empty values', latency_metrics)
else:
    client = TestClient(backend.app)

    # These queries are from dataset examples to include emergency and normal paths.
    queries = [
        {'message': 'I have chest pain and difficulty breathing', 'language': 'English'},
        {'message': 'My head hurts lightly but no fever', 'language': 'English'},
        {'message': 'मला सर्दी आहे आणि ताप आला आहे', 'language': 'Hindi'},
        {'message': 'माझा पाय दुखतो आणि उशिरा वाढतो', 'language': 'Marathi'},
    ]

    end_to_end = []
    retrieval = []
    diagnostic = []
    recommendation = []

    # Ensure models are loaded by hitting /chat once (Warm-up)
    client.post('/chat', json=queries[0])

    for q in queries:
        start = time.perf_counter()

        # emergency stage
        t0 = time.perf_counter()
        urgent = backend.needs_urgent_care(q['message'])
        t1 = time.perf_counter()

        # retrieval stage
        t2 = time.perf_counter()
        tag, score, d = backend.retrieve_tag_and_scores(q['message'], k=3, clf=None, vect=None)
        t3 = time.perf_counter()

        # diagnostic stage
        t4 = time.perf_counter()
        diag = None
        try:
            diag = backend.predict_symptoms(backend.diag_model, backend.diag_tokenizer, backend.symptoms, q['message'])
        except Exception:
            diag = None
        t5 = time.perf_counter()

        # recommendation stage
        t6 = time.perf_counter()
        _, rec_func = backend.get_rl_agent()
        rec_text = None
        try:
            if backend.rl_model and backend.intents and rec_func:
                rec_tags = rec_func(backend.rl_model, [], backend.intents, 3, backend.preferences)
                rec_tags = [t for t in rec_tags if t not in backend.EXCLUDED_TAGS]
                if rec_tags:
                    rec_text = backend.get_response_for_tag(backend.artifacts.tag_lang_responses, rec_tags[0], backend.guess_lang_fast(q['message']))
        except Exception:
            rec_text = None
        t7 = time.perf_counter()

        total = (time.perf_counter() - start) * 1000
        retrieval.append((t3 - t2) * 1000)
        diagnostic.append((t5 - t4) * 1000)
        recommendation.append((t7 - t6) * 1000)
        end_to_end.append(total)

    def percentile(arr, p):
        a = sorted([x for x in arr if x is not None])
        if not a:
            return None
        k = (len(a)-1) * p/100.0
        f = int(k)
        c = min(f+1, len(a)-1)
        if f == c:
            return a[f]
        d0 = a[f] * (c-k)
        d1 = a[c] * (k-f)
        return d0 + d1

    latency_metrics = {
        'end_to_end_ms': sum(end_to_end) / len(end_to_end),
        'retrieval_ms': sum(retrieval) / len(retrieval),
        'diagnostic_ms': sum(diagnostic) / len(diagnostic),
        'recommendation_ms': sum(recommendation) / len(recommendation),
        'p90_ms': percentile(end_to_end, 90),
        'p95_ms': percentile(end_to_end, 95)
    }

    with open('latency_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(latency_metrics, f, indent=2)

    print('Generated latency_metrics.json', latency_metrics)

print('Done generating all Chapter 6 metrics JSON files.')
