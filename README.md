# Telemedicine Chatbot (Fast)

## What changed (fixes + speed)

- Fixed `load_intents_from_folder()` duplication bug.
- Moved augmentation + discriminator training OFF Streamlit startup (run `precompute_artifacts.py` once).
- Precomputed SentenceTransformer embeddings to `artifacts/corpus_vecs.npy`.
- Retrieval uses normalized dot product + argmax/argpartition (no full sort).
- No per-query scan for responses; uses `tag_lang_responses.json`.
- Removed hardcoded Gmail password (use Streamlit secrets / env vars).
- Added GAN-based synthetic data generation (text_gan.py).
- Integrated RL-based personalization (rl_agent.py).
- Enhanced diagnostic accuracy with BERT multi-label (diagnostic_model.py).
- Full framework evaluation with user feedback (eval_framework.py).

## Quick start

1. Put your dataset JSON files under `Dataset/` (or set `DATA_DIR` env var).
2. Precompute:
   python precompute_artifacts.py --data_dir Dataset --artifacts_dir artifacts
3. Train models:
   python diagnostic_model.py --data_dir Dataset --out artifacts/diagnostic_model.pkl
   python rl_agent.py
4. Run:
   python backend.py

## Secrets (optional email)

Create `.streamlit/secrets.toml`:

[gmail]
sender_email = "you@gmail.com"
sender_password = "your_app_password"
