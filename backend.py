"""
Telemedicine Chatbot Backend API

FastAPI backend for the telemedicine chatbot.
Handles authentication, chat processing, and model inference.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from contextlib import asynccontextmanager

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import numpy as np
import re
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import joblib
from auth_db import init_db, register_user, authenticate_user, get_user_initial

# Lazy imports for heavy libraries
def get_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        return None

def get_deberta():
    try:
        from transformers import AutoModel, AutoTokenizer
        return AutoModel, AutoTokenizer
    except ImportError:
        return None, None

def get_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None

def get_rl_agent():
    try:
        from rl_agent import load_rl_agent, recommend_with_rl
        return load_rl_agent, recommend_with_rl
    except ImportError:
        return None, None
import uvicorn

# -------------------------
# App config
# -------------------------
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

# Language mapping from frontend values to backend codes
LANG_MAPPING = {
    "auto": "auto",
    "english": "en",
    "en": "en",
    "hindi": "hi", 
    "hi": "hi",
    "marathi": "mr",
    "mr": "mr"
}

# -------------------------
# Pydantic models
# -------------------------
class UserRegister(BaseModel):
    name: str
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

class ChatMessage(BaseModel):
    message: str
    language: str = "auto"

class TokenResponse(BaseModel):
    token: str
    user: dict

class ChatResponse(BaseModel):
    response: str
    urgent: bool
    recommendation: Optional[str] = None
    recommended_tag: Optional[str] = None

class FeedbackRequest(BaseModel):
    recommendation: str
    liked: bool

# -------------------------
# Global state
# -------------------------
artifacts = None
embedder = None
classifier = None
diag_model = None
diag_tokenizer = None
symptoms = None
rl_model = None
pattern_tags = None
intents = None
preferences = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global artifacts, embedder, classifier, diag_model, rl_model, pattern_tags, intents, preferences
    try:
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Artifacts:
            embed_model: str
            corpus_texts: List[str]
            corpus_vecs: np.ndarray
            tag_lang_responses: Dict[str, Dict[str]]

        def _read_json(path: Path) -> dict:
            return json.loads(path.read_text(encoding="utf-8"))

        ad = Path(ARTIFACTS_DIR)
        config_path = ad / "config.json"
        corpus_meta_path = ad / "corpus_meta.json"
        vecs_path = ad / "corpus_vecs.npy"
        tag_resp_path = ad / "tag_lang_responses.json"

        missing = [p for p in [config_path, corpus_meta_path, vecs_path, tag_resp_path] if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Artifacts not found: {missing}")

        cfg = _read_json(config_path)
        cm = _read_json(corpus_meta_path)
        corpus_texts = cm["corpus_texts"]

        corpus_vecs = np.load(vecs_path).astype(np.float32)
        norms = np.linalg.norm(corpus_vecs, axis=1, keepdims=True) + 1e-9
        corpus_vecs = corpus_vecs / norms

        tag_lang_responses = _read_json(tag_resp_path)

        artifacts = Artifacts(
            embed_model=cfg["embed_model"],
            corpus_texts=corpus_texts,
            corpus_vecs=corpus_vecs,
            tag_lang_responses=tag_lang_responses,
        )

        # Load embedder using lazy import - use Sentence Transformers
        # DebertaModel, DebertaTokenizer = get_deberta()
        # if DebertaModel and DebertaTokenizer:
        #     # Use DeBERTa for embeddings
        #     deberta_model = DebertaModel.from_pretrained(artifacts.embed_model)
        #     deberta_tokenizer = DebertaTokenizer.from_pretrained(artifacts.embed_model)
        #     embedder = {"model": deberta_model, "tokenizer": deberta_tokenizer, "type": "deberta"}
        #     print(f"Loaded DeBERTa model: {artifacts.embed_model}")
        # else:
            # Fallback to Sentence Transformers
        SentenceTransformer = get_sentence_transformer()
        if SentenceTransformer:
            embedder = SentenceTransformer(artifacts.embed_model)
            print(f"Loaded Sentence Transformer: {artifacts.embed_model}")
        else:
            embedder = None
            print("No embedding model available")

        # Classifier not used, using similarity search

        # Load diagnostic model
        diag_path = ad / "diagnostic_model.pkl"
        if diag_path.exists():
            diag_model = joblib.load(diag_path)

        # Load pattern tags
        pattern_tags = [m["tag"] for m in cm["corpus_meta"]]

        # Load RL model using lazy import
        load_rl_agent_func, _ = get_rl_agent()
        rl_path = ad / "rl_agent.zip"
        if rl_path.exists() and load_rl_agent_func:
            rl_model = load_rl_agent_func(str(rl_path))

        # Set intents and preferences
        intents = list(pattern_tags) if pattern_tags else []
        preferences = {tag: 0.0 for tag in intents} if intents else {}

    except Exception as e:
        print(f"Failed to load models: {e}")
        # Continue without models

    yield

    # Shutdown
    pass

# -------------------------
# FastAPI app
# -------------------------
app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBearer()

# Simple token storage (in production, use JWT or proper session management)
user_sessions = {}

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    token = credentials.credentials
    if token not in user_sessions:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    return user_sessions[token]

# -------------------------
# Helpers
# -------------------------
def needs_urgent_care(text: str) -> bool:
    t = text.lower()
    return any(flag.lower() in t for flag in RED_FLAGS)

def guess_lang_fast(text: str) -> str:
    for ch in text:
        if "\u0900" <= ch <= "\u097F":
            return "hi"
    return "en"

def top_k_indices(sim: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return np.array([int(sim.argmax())], dtype=np.int32)
    k = min(k, sim.shape[0])
    idx = np.argpartition(-sim, kth=k - 1)[:k]
    idx = idx[np.argsort(-sim[idx])]
    return idx.astype(np.int32)

def retrieve_tag_and_scores(query: str, k: int, clf, vect) -> Tuple[str, float, List[Tuple[str, float, str]]]:
    if not embedder or not artifacts:
        return "general", 0.0, []

    # Quick rule-based guards for very short greetings to avoid noisy embeddings
    greeting_tokens = {"hi", "hello", "hey", "namaste", "hai", "hii", "helo"}
    q_clean = re.sub(r"[^\w\s\u0900-\u097F]", "", query.lower()).strip()
    if q_clean in greeting_tokens or any(q_clean.startswith(gt + " ") for gt in greeting_tokens):
        debug = [(q_clean, 1.0, "greetings")]
        return "greetings", 1.0, debug

    # Check for exact match
    query_lower = query.lower()
    for i, text in enumerate(artifacts.corpus_texts):
        if text.lower() == query_lower:
            return pattern_tags[i], 1.0, [(text, 1.0, pattern_tags[i])]

    # No keyword overrides - let the model handle all predictions

    # Handle different embedder types
    if isinstance(embedder, dict) and embedder.get("type") == "deberta":
        # Use DeBERTa for embeddings
        torch = get_torch()
        if not torch:
            return "general", 0.0, []
        inputs = embedder["tokenizer"](query, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = embedder["model"](**inputs)
            # Use mean pooling of last hidden state
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            # Normalize embeddings
            q = embeddings / np.linalg.norm(embeddings)
    else:
        # Use Sentence Transformers
        q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]

    sim = artifacts.corpus_vecs @ q
    idxs = top_k_indices(sim, k=k)
    best_idx = int(idxs[0])
    best_tag = pattern_tags[best_idx] if pattern_tags else "general"
    best_score = float(sim[best_idx])

    # If confidence is too low, return unknown
    if best_score < 0.0:
        return "unknown", best_score, []

    debug = [(artifacts.corpus_texts[i], float(sim[i]), pattern_tags[i] if pattern_tags else "unknown") for i in idxs]
    return best_tag, best_score, debug

def predict_symptoms(model, tokenizer, symptoms, query: str) -> str:
    if not model:
        return ""
    try:
        torch = get_torch()
        if not torch:
            return ""
        inputs = tokenizer(query, return_tensors="pt", truncation=True, padding=True, max_length=128)
        outputs = model(**inputs)
        probs = torch.sigmoid(outputs.logits).detach().numpy()[0]
        predicted = [symptoms[i] for i in range(len(symptoms)) if probs[i] > 0.5]
        if predicted:
            return f"Possible symptoms: {', '.join(predicted)}. Consult a doctor."
    except:
        pass
    return ""

def classify_query(clf, vect, query: str) -> str:
    if not clf:
        return None
    try:
        torch = get_torch()
        if not torch:
            return None
        inputs = clf["tokenizer"](query, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = clf["model"](**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
            tag = clf["label_encoder"][pred]
            return tag
    except:
        return None

def get_response_for_tag(tag_lang_responses: Dict[str, Dict[str, str]], tag: str, lang: str) -> str:
    if tag == "unknown":
        return "I'm sorry, I don't have knowledge on that topic yet. Please consult a healthcare professional for advice."

    if not tag_lang_responses:
        return "I couldn't find a response for that."

    m = tag_lang_responses.get(tag) or {}
    if lang in m:
        return m[lang]
    if "en" in m:
        return m["en"]
    for _, resp in m.items():
        return resp
    return "I couldn't find a response for that."

def format_reply(text: str, urgent: bool) -> str:
    if urgent:
        return (
            "Possible emergency warning\n\n"
            "Your message includes symptoms that can be serious. "
            "Please seek urgent medical care immediately or call your local emergency number.\n\n"
            f"General info: {text}"
        )
    return text

def get_email_config() -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Returns sender_email, sender_password, receiver_email.
    """
    # Env vars first
    sender_email = os.getenv("GMAIL_SENDER_EMAIL")
    sender_password = os.getenv("GMAIL_SENDER_PASSWORD")
    receiver_email = os.getenv("GMAIL_RECEIVER_EMAIL")

    # Try reading secrets.toml directly (Streamlit secrets don't work in FastAPI)
    try:
        secrets_path = BASE_DIR / ".streamlit" / "secrets.toml"
        if secrets_path.exists():
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib
            with open(secrets_path, "rb") as f:
                secrets = tomllib.load(f)
            
            # Try both formats: [gmail] section and direct keys
            gmail = secrets.get("gmail", {})
            if isinstance(gmail, dict) and gmail:
                sender_email = sender_email or gmail.get("sender_email")
                sender_password = sender_password or gmail.get("sender_password")
                receiver_email = receiver_email or gmail.get("receiver_email")
            else:
                # Direct keys at root level
                sender_email = sender_email or secrets.get("sender_email")
                sender_password = sender_password or secrets.get("sender_password")
                receiver_email = receiver_email or secrets.get("receiver_email")
    except Exception:
        pass

    return sender_email, sender_password, receiver_email

def send_email(subject: str, body: str, to_email: str) -> bool:
    sender_email, sender_password, _ = get_email_config()
    if not sender_email or not sender_password:
        print(f"Email not configured. Would send to {to_email}: {subject}")
        return True  # Return success for demo purposes

    try:
        print(f"Attempting to send email from {sender_email} to {to_email}")
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        print("Connecting to SMTP server...")
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        print("Logging in...")
        server.login(sender_email, sender_password)
        print("Sending email...")
        server.sendmail(sender_email, to_email, msg.as_string())
        server.quit()
        print("Email sent successfully")
        return True
    except Exception as e:
        print(f"Email failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# -------------------------
# API endpoints
# -------------------------
@app.get("/")
async def root():
    html_path = BASE_DIR / "frontend.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"), media_type="text/html")
    raise HTTPException(status_code=404, detail="Frontend not found")

@app.post("/register", response_model=TokenResponse)
async def register(user: UserRegister):
    success, msg = register_user(DB_PATH, user.email, user.password, user.name)
    if not success:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

    # Create session token
    token = f"{user.email}_{datetime.now().timestamp()}"
    user_sessions[token] = {"email": user.email, "name": user.name}

    return TokenResponse(token=token, user={"email": user.email, "name": user.name})

@app.post("/login", response_model=TokenResponse)
async def login(user: UserLogin):
    success, name = authenticate_user(DB_PATH, user.email, user.password)
    if not success:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    # Create session token
    token = f"{user.email}_{datetime.now().timestamp()}"
    user_sessions[token] = {"email": user.email, "name": name}

    return TokenResponse(token=token, user={"email": user.email, "name": name})

@app.post("/chat", response_model=ChatResponse)
async def chat(chat_msg: ChatMessage, user=Depends(get_current_user)):
    if not embedder or not artifacts:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models not loaded")

    message = chat_msg.message
    lang = chat_msg.language

    # Map frontend language values to backend codes
    mapped_lang = LANG_MAPPING.get(lang.lower(), "en")
    
    urgent = needs_urgent_care(message)
    resolved_lang = guess_lang_fast(message) if mapped_lang == "auto" else mapped_lang

    tag, score, debug = retrieve_tag_and_scores(query=message, k=3, clf=None, vect=None)
    response = get_response_for_tag(artifacts.tag_lang_responses, tag, resolved_lang)

    # Add diagnostic if available
    if diag_model:
        diag = predict_symptoms(diag_model, diag_tokenizer, symptoms, message)
        if diag:
            response += "\n\n" + diag

    # RL personalized suggestion
    recommendation = None
    recommended_tag = None
    _, recommend_with_rl_func = get_rl_agent()
    if rl_model and intents and recommend_with_rl_func and tag not in EXCLUDED_TAGS:
        rec_tags = recommend_with_rl_func(rl_model, [], intents, 3, preferences)
        # Filter out excluded tags
        rec_tags = [t for t in rec_tags if t not in EXCLUDED_TAGS]
        if rec_tags:
            recommended_tag = rec_tags[0]
            recommendation = get_response_for_tag(artifacts.tag_lang_responses, recommended_tag, resolved_lang)

    response = format_reply(response, urgent)

    return ChatResponse(response=response, urgent=urgent, recommendation=recommendation, recommended_tag=recommended_tag)

@app.get("/user")
async def get_user_info(user=Depends(get_current_user)):
    return user

@app.post("/feedback")
async def feedback(fb: FeedbackRequest):
    global preferences
    if preferences and fb.recommendation in preferences:
        preferences[fb.recommendation] += 1 if fb.liked else -1
    return {"message": "Feedback received"}

class EmailRequest(BaseModel):
    subject: str
    body: str
    to_email: str

@app.post("/send-email")
async def send_email_endpoint(email_req: EmailRequest, user=Depends(get_current_user)):
    success = send_email(email_req.subject, email_req.body, email_req.to_email)
    if not success:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to send email")
    return {"message": "Email sent successfully"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)