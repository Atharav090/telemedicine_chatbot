"""
Streamlit Telemedicine Chatbot (FAST VERSION)

Key performance changes vs your original:
1) NO augmentation / discriminator training at Streamlit startup.
2) NO corpus embedding at startup. We load precomputed corpus_vecs.npy.
3) Retrieval uses normalized dot product + argmax/argpartition (no full sort).
4) No per-query scan of corpus_meta to collect responses; we pre-load tag->lang->response map.
5) Gmail password is NOT hardcoded. Uses Streamlit secrets or environment variables.

Before running:
1) Run precompute:
   python precompute_artifacts.py --data_dir Dataset --artifacts_dir artifacts

2) Add Streamlit secrets (recommended):
   .streamlit/secrets.toml

   [gmail]
   sender_email = "you@gmail.com"
   sender_password = "your_app_password"
   receiver_email = "clinic@gmail.com"   # optional

Or set environment variables:
   GMAIL_SENDER_EMAIL, GMAIL_SENDER_PASSWORD, GMAIL_RECEIVER_EMAIL

Run:
  streamlit run app.py
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from sentence_transformers import SentenceTransformer
import joblib
from rl_agent import load_rl_agent, recommend_with_rl
import torch
from auth_db import init_db, register_user, authenticate_user, get_user_initial

# Email
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# -------------------------
# App config
# -------------------------
st.set_page_config(page_title="Telemedicine Chatbot", layout="wide")

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "Dataset"))).resolve()
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(BASE_DIR / "artifacts"))).resolve()
DB_PATH = str(BASE_DIR / "users.db")

init_db(DB_PATH)

# Emergency / safety
DISCLAIMER = (
    "I am not a doctor. This chatbot provides general information and cannot diagnose. "
    "If this may be an emergency, seek urgent medical care or call your local emergency number."
)

RED_FLAGS = [
    # English
    "chest pain", "severe bleeding", "difficulty breathing", "loss of consciousness",
    "seizure", "suicidal", "vision loss", "high fever", "poison",
    # Hindi / Marathi (Devanagari)
    "सीने में दर्द", "सांस लेने में कठिनाई", "दौरा", "आत्महत्या",
    "खून बहना", "बेहोशी", "जहरीला", "तेज बुखार",
]

SUPPORTED_LANGS = ["en", "hi", "mr"]

EXCLUDED_TAGS = {"greetings", "goodbye", "age", "name", "treatment"}

# Modern CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

body {
    background-color: #f8fafc;
    color: #1e293b;
}

.navbar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    padding: 1rem 2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

.logo {
    font-size: 1.5rem;
    font-weight: 700;
    color: #2563eb;
}

.profile-icon {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background-color: #2563eb;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    cursor: pointer;
}

.sidebar {
    background-color: #f1f5f9;
    padding: 1rem;
    height: 100vh;
    border-right: 1px solid #e2e8f0;
}

.main-content {
    padding: 2rem;
    background-color: #ffffff;
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    margin: 1rem;
}

.chat-container {
    max-height: 600px;
    overflow-y: auto;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 1rem;
    background-color: #f8fafc;
}

.message {
    margin-bottom: 1rem;
    padding: 0.75rem;
    border-radius: 8px;
    max-width: 80%;
}

.user-message {
    background-color: #2563eb;
    color: white;
    margin-left: auto;
    text-align: right;
}

.assistant-message {
    background-color: #e2e8f0;
    color: #1e293b;
}

.recommendation {
    background-color: #fef3c7;
    border: 1px solid #f59e0b;
    padding: 0.5rem;
    border-radius: 4px;
    margin-top: 0.5rem;
}

.dropdown-btn {
    background: none;
    border: none;
    color: #2563eb;
    cursor: pointer;
    text-decoration: underline;
}

.form-container {
    max-width: 400px;
    margin: 2rem auto;
    padding: 2rem;
    background-color: #ffffff;
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

.btn {
    background-color: #2563eb;
    color: white;
    border: none;
    padding: 0.75rem 1.5rem;
    border-radius: 4px;
    cursor: pointer;
    font-weight: 500;
    width: 100%;
}

.btn:hover {
    background-color: #1d4ed8;
}

.input {
    width: 100%;
    padding: 0.75rem;
    border: 1px solid #d1d5db;
    border-radius: 4px;
    margin-bottom: 1rem;
}

@media (max-width: 768px) {
    .navbar {
        padding: 1rem;
    }
    .main-content {
        margin: 0.5rem;
        padding: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)

# Session state
if "page" not in st.session_state:
    st.session_state.page = "login"
if "user" not in st.session_state:
    st.session_state.user = None
if "chat" not in st.session_state:
    st.session_state.chat = []

# -------------------------
# Helpers
# -------------------------
def needs_urgent_care(text: str) -> bool:
    t = text.lower()
    return any(flag.lower() in t for flag in RED_FLAGS)

def guess_lang_fast(text: str) -> str:
    """
    Fast language guess:
    - If Devanagari characters exist: hi (default; user can override to mr)
    - Else: en
    """
    for ch in text:
        if "\u0900" <= ch <= "\u097F":  # Devanagari block
            return "hi"
    return "en"

@dataclass(frozen=True)
class Artifacts:
    embed_model: str
    corpus_texts: List[str]
    corpus_vecs: np.ndarray  # shape (N, D), float32, normalized
    tag_lang_responses: Dict[str, Dict[str, str]]

def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def load_artifacts(artifacts_dir: str) -> Artifacts:
    ad = Path(artifacts_dir)

    config_path = ad / "config.json"
    corpus_meta_path = ad / "corpus_meta.json"
    vecs_path = ad / "corpus_vecs.npy"
    tag_resp_path = ad / "tag_lang_responses.json"

    missing = [p for p in [config_path, corpus_meta_path, vecs_path, tag_resp_path] if not p.exists()]
    if missing:
        msg = (
            "Artifacts not found. Please run precompute first:\n\n"
            "python precompute_artifacts.py --data_dir Dataset --artifacts_dir artifacts\n\n"
            f"Missing: {', '.join(str(p.name) for p in missing)}"
        )
        raise FileNotFoundError(msg)

    cfg = _read_json(config_path)
    cm = _read_json(corpus_meta_path)
    corpus_texts = cm["corpus_texts"]

    corpus_vecs = np.load(vecs_path).astype(np.float32)
    # Safety: ensure normalized
    norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True) + 1e-9
    corpus_vecs = corpus_vecs / norms

    tag_lang_responses = _read_json(tag_resp_path)

    return Artifacts(
        embed_model=cfg["embed_model"],
        corpus_texts=corpus_texts,
        corpus_vecs=corpus_vecs,
        tag_lang_responses=tag_lang_responses,
    )

@st.cache_resource(show_spinner=False)
def load_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)

@st.cache_resource(show_spinner=False)
def load_classifier(artifacts_dir: str):
    ad = Path(artifacts_dir)
    model_path = ad / "mlp_model.pkl"
    vect_path = ad / "tfidf_vectorizer.pkl"
    if model_path.exists() and vect_path.exists():
        clf = joblib.load(model_path)
        vect = joblib.load(vect_path)
        return clf, vect
    return None, None

@st.cache_resource(show_spinner=False)
def load_diagnostic_model(artifacts_dir: str):
    model_path = Path(artifacts_dir) / "diagnostic_model.pkl"
    if model_path.exists():
        return joblib.load(model_path)
    return None, None, None

@st.cache_resource(show_spinner=False)
def load_rl_model(artifacts_dir: str):
    model_path = Path(artifacts_dir) / "rl_agent.zip"
    if model_path.exists():
        return load_rl_agent(str(model_path))
    return None

def top_k_indices(sim: np.ndarray, k: int) -> np.ndarray:
    """
    Fast top-k without sorting entire array.
    """
    if k <= 1:
        return np.array([int(sim.argmax())], dtype=np.int32)
    k = min(k, sim.shape[0])
    idx = np.argpartition(-sim, kth=k - 1)[:k]
    # sort top-k only
    idx = idx[np.argsort(-sim[idx])]
    return idx.astype(np.int32)

def retrieve_best_tag_and_score(art: Artifacts, embedder: SentenceTransformer, query: str, k: int = 3) -> Tuple[str, float]:
    q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]
    sim = art.corpus_vecs @ q  # dot product == cosine similarity (normalized)
    idx0 = int(sim.argmax())
    best_text = art.corpus_texts[idx0]

    # We do not store tag per pattern in the fast artifacts to keep them small.
    # Instead, we infer tag by using a second map: tag_lang_responses keyed by tag, but we need tag itself.
    # Solution: store pattern->tag mapping via hash in corpus_meta.json? (lighter than full scan per query)
    # Here we load corpus_meta once (in memory) with parallel list of tags.
    # Implemented below in load_pattern_tags().

    # placeholder, replaced after tags loaded
    raise RuntimeError("retrieve_best_tag_and_score requires pattern_tags loaded.")

@st.cache_resource(show_spinner=False)
def load_pattern_tags(artifacts_dir: str) -> List[str]:
    cm = _read_json(Path(artifacts_dir) / "corpus_meta.json")
    return [m["tag"] for m in cm["corpus_meta"]]

def predict_symptoms(model, tokenizer, symptoms, query: str) -> str:
    if model is None:
        return ""
    inputs = tokenizer(query, return_tensors="pt", truncation=True, padding=True, max_length=128)
    outputs = model(**inputs)
    probs = torch.sigmoid(outputs.logits).detach().numpy()[0]
    predicted = [symptoms[i] for i in range(len(symptoms)) if probs[i] > 0.5]
    if predicted:
        return f"Possible symptoms: {', '.join(predicted)}. Consult a doctor."
    return ""

def classify_query(clf, vect, query: str) -> str:
    if clf is None or vect is None:
        return None
    X = vect.transform([query])
    pred = clf.predict(X)[0]
    return pred

def get_response_for_tag(tag_lang_responses: Dict[str, Dict[str, str]], tag: str, lang: str) -> str:
    """
    Pick response in requested language; fallback chain: lang -> en -> any.
    """
    m = tag_lang_responses.get(tag) or {}
    if lang in m:
        return m[lang]
    if "en" in m:
        return m["en"]
    # fallback to first available
    for _, resp in m.items():
        return resp
    return "I couldn't find a response for that."

def save_feedback(feedback_type: str, response: str):
    feedback = {"type": feedback_type, "response": response, "timestamp": datetime.now().isoformat()}
    Path("feedback.jsonl").open("a").write(json.dumps(feedback) + "\n")

def get_email_config() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns sender_email, sender_password, receiver_email.

    Notes:
    - Streamlit raises StreamlitSecretNotFoundError if you *access* st.secrets and no secrets.toml exists.
    - Email is optional, so we read env vars first and then *safely* try Streamlit secrets.
    """
    # Env vars first (works even if no secrets.toml)
    sender_email = os.getenv("GMAIL_SENDER_EMAIL")
    sender_password = os.getenv("GMAIL_SENDER_PASSWORD")
    receiver_email = os.getenv("GMAIL_RECEIVER_EMAIL")

    # Streamlit secrets (safe)
    try:
        gmail = st.secrets.get("gmail", {})
        if isinstance(gmail, dict):
            sender_email = sender_email or gmail.get("sender_email")
            sender_password = sender_password or gmail.get("sender_password")
            receiver_email = receiver_email or gmail.get("receiver_email")
    except StreamlitSecretNotFoundError:
        # No secrets configured -> keep email disabled unless env vars exist
        pass
    except Exception:
        # Secrets file exists but is malformed -> keep email disabled
        pass

    return sender_email, sender_password, receiver_email

def send_email(subject: str, body: str, to_email: str) -> bool:
    sender_email, sender_password, _ = get_email_config()
    if not sender_email or not sender_password:
        st.error("Email is not configured. Add gmail secrets or env vars.")
        return False

    try:
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, to_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        st.error(f"Email failed: {e}")
        return False

def format_reply(text: str, urgent: bool) -> str:
    if urgent:
        return (
            "Possible emergency warning\n\n"
            "Your message includes symptoms that can be serious. "
            "Please seek urgent medical care immediately or call your local emergency number.\n\n"
            f"General info: {text}"
        )
    return text

# -------------------------
# UI
# -------------------------
if st.session_state.page == "login":
    st.markdown('<div class="form-container">', unsafe_allow_html=True)
    st.header("Login")
    email = st.text_input("Email", key="login_email")
    password = st.text_input("Password", type="password", key="login_password")
    if st.button("Login", key="login_btn"):
        success, name = authenticate_user(DB_PATH, email, password)
        if success:
            st.session_state.user = {"email": email, "name": name}
            st.session_state.page = "main"
            st.rerun()
        else:
            st.error("Invalid credentials")
    if st.button("Go to Register", key="to_register"):
        st.session_state.page = "register"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

elif st.session_state.page == "register":
    st.markdown('<div class="form-container">', unsafe_allow_html=True)
    st.header("Register")
    name = st.text_input("Name", key="reg_name")
    email = st.text_input("Email", key="reg_email")
    password = st.text_input("Password", type="password", key="reg_password")
    if st.button("Register", key="reg_btn"):
        success, msg = register_user(DB_PATH, email, password, name)
        if success:
            st.success(msg)
            st.session_state.page = "login"
            st.rerun()
        else:
            st.error(msg)
    if st.button("Go to Login", key="to_login"):
        st.session_state.page = "login"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

else:
    # Main UI
    # Navbar
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('<div class="navbar"><div class="logo">Telemedicine Chatbot</div></div>', unsafe_allow_html=True)
    with col2:
        initial = get_user_initial(st.session_state.user["name"]) if st.session_state.user else "U"
        if st.button(initial, key="profile"):
            st.session_state.page = "login"
            st.session_state.user = None
            st.session_state.chat = []
            st.rerun()

    # Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar">', unsafe_allow_html=True)
        st.write(f"**User:** {st.session_state.user['name']}")
        st.write(f"**Email:** {st.session_state.user['email']}")
        lang_mode = st.radio("Reply language", ["Auto", "English", "Hindi", "Marathi"], index=0)
        if st.button("Logout"):
            st.session_state.page = "login"
            st.session_state.user = None
            st.session_state.chat = []
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # Main Content
    st.markdown('<div class="main-content">', unsafe_allow_html=True)
    st.header("Telemedicine Chatbot")
    st.write("Your AI-powered medical assistant for general health inquiries. Remember, this is not a substitute for professional medical advice.")
    st.info(DISCLAIMER)

    # Load artifacts
    try:
        art = load_artifacts(str(ARTIFACTS_DIR))
        pattern_tags = load_pattern_tags(str(ARTIFACTS_DIR))
        clf, vect = load_classifier(str(ARTIFACTS_DIR))
        diag_model, diag_tokenizer, symptoms = load_diagnostic_model(str(ARTIFACTS_DIR))
        rl_model = load_rl_model(str(ARTIFACTS_DIR))
        embedder = load_embedder(art.embed_model)
    except Exception as e:
        st.error(str(e))
        st.stop()

    # Chat input
    user_msg = st.chat_input("Describe your symptoms or ask a health question...")

    def resolve_lang(text: str) -> str:
        if lang_mode == "English":
            return "en"
        if lang_mode == "Hindi":
            return "hi"
        if lang_mode == "Marathi":
            return "mr"
        return guess_lang_fast(text)

    def retrieve_tag_and_scores(query: str, k: int, clf, vect) -> Tuple[str, float, List[Tuple[str, float, str]]]:
        q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]
        sim = art.corpus_vecs @ q
        idxs = top_k_indices(sim, k=k)
        best_idx = int(idxs[0])
        best_tag = pattern_tags[best_idx]
        best_score = float(sim[best_idx])

        if best_score < 0.5:
            class_tag = classify_query(clf, vect, query)
            if class_tag:
                best_tag = class_tag
                best_score = 0.5

        debug = [(art.corpus_texts[i], float(sim[i]), pattern_tags[i]) for i in idxs]
        return best_tag, best_score, debug

    if user_msg:
        st.session_state.chat.append(("user", user_msg))

        urgent = needs_urgent_care(user_msg)
        lang = resolve_lang(user_msg)

        tag, score, debug = retrieve_tag_and_scores(user_msg, k=3, clf=clf, vect=vect)
        response = get_response_for_tag(art.tag_lang_responses, tag, lang)
        diag = predict_symptoms(diag_model, diag_tokenizer, symptoms, user_msg)
        if diag:
            response += "\n\n" + diag

        # RL personalized suggestion
        if rl_model:
            history = [len(m) for m in st.session_state.chat[-5:]]
            rec_indices = recommend_with_rl(rl_model, history, top_k=5)
            suggestions = []
            for rec_idx in rec_indices:
                if rec_idx < len(pattern_tags):
                    rec_tag = pattern_tags[rec_idx]
                    if rec_tag not in EXCLUDED_TAGS:
                        rec_resp = get_response_for_tag(art.tag_lang_responses, rec_tag, lang)
                        suggestions.append(rec_resp)
                        break  # only one
            if suggestions:
                response += f"\n\nYou might find this helpful: {suggestions[0][:100]}"
                if len(suggestions[0]) > 100:
                    with st.expander("Read full recommendation"):
                        st.write(suggestions[0])

        response = format_reply(response, urgent)

        st.session_state.chat.append(("assistant", response))

    # Render chat
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for role, msg in st.session_state.chat:
        if role == "user":
            st.markdown(f'<div class="message user-message">{msg}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="message assistant-message">{msg}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Debug
    with st.expander("Debug: Retrieval details"):
        if st.session_state.chat:
            last_user = None
            for r, m in reversed(st.session_state.chat):
                if r == "user":
                    last_user = m
                    break
            if last_user:
                tag, score, debug = retrieve_tag_and_scores(last_user, k=3, clf=clf, vect=vect)
                st.write(f"**Best tag:** `{tag}`  |  **Score:** {score:.3f}")
                st.table([{"pattern": p, "score": round(s, 3), "tag": t} for p, s, t in debug])

    st.markdown('</div>', unsafe_allow_html=True)


