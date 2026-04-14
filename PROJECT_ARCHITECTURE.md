# Telemedicine Chatbot - Complete Project Architecture & Flow

## 📋 Executive Summary

This is a **Multilingual AI-powered Telemedicine Chatbot** supporting English, Hindi, and Marathi. It combines semantic similarity search, deep learning diagnostics, reinforcement learning personalization, and synthetic data generation (GAN) to provide intelligent health guidance with emergency detection.

---

## 🏗️ Architecture Overview

### High-Level System Design

```
┌─────────────────────────────────────────────────────────────────┐
│                         FRONTEND LAYER                          │
├─────────────────────────────────────────────────────────────────┤
│  • frontend.html (Modern React-like HTML UI)                    │
│  • Authentication (Login/Register)                              │
│  • Language Selection (Auto/English/Hindi/Marathi)              │
│  • Chat Interface with Real-time Messages                       │
│  • Email & Recommendation Features                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTP API Calls
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    BACKEND API LAYER (FastAPI)                  │
├─────────────────────────────────────────────────────────────────┤
│  ▪ backend.py - FastAPI Server on Port 8000                     │
│  ▪ Authentication Endpoints (/register, /login)                 │
│  ▪ Chat Processing (/chat)                                      │
│  ▪ User Management (/user)                                      │
│  ▪ Feedback Processing (/feedback)                              │
│  ▪ Email Service (/send-email)                                  │
│  ▪ Token-based Session Management                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐
│  DATABASE LAYER  │ │  ML MODEL LAYER  │ │ AUXILIARY SERVICES
├──────────────────┤ ├──────────────────┤ ├──────────────────┤
│ users.db (SQLite)│ │ • Embeddings     │ │ • Gmail SMTP     │
│ Auth Management  │ │ • Intent Tags    │ │ • Language Detect│
│ User Sessions    │ │ • Diagnostics    │ │ • Emergency Flags│
│                  │ │ • RL Agent       │ │                  │
└──────────────────┘ └──────────────────┘ └──────────────────┘
```

---

## 🔄 Complete Data Flow

### 1️⃣ **User Registration/Login Flow**

```
USER INPUTS EMAIL & PASSWORD
           ↓
    [frontend.html]
           ↓
   POST /register or /login
           ↓
    [backend.py → auth_db.py]
           ↓
    SQLite DB (users.db)
    - Hash password with security
    - Store user credentials
           ↓
   Generate Session Token
   (Format: email_timestamp)
           ↓
   Store in user_sessions dict
           ↓
   Return TokenResponse with token & user info
           ↓
   Frontend stores token for subsequent requests
```

### 2️⃣ **Chat Message Processing Flow**

```
USER TYPES MESSAGE
           ↓
    [frontend.html]
           ↓
   POST /chat with ChatMessage {message, language}
           ↓
    [backend.py → get_current_user() validates token]
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 1. PREPROCESS & SAFETY CHECK                    │
   ├─────────────────────────────────────────────────┤
   │ • Check for RED_FLAGS (emergency keywords)      │
   │   - English: "chest pain", "severe bleeding"    │
   │   - Hindi/Marathi: "सीने में दर्द", etc.             |
   │ • Auto-detect language if set to "auto"         │
   │ • Map language to code (en/hi/mr)               │
   └─────────────────────────────────────────────────┘
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 2. INTENT RETRIEVAL (Semantic Search)           │
   ├─────────────────────────────────────────────────┤
   │ Query → Embedding (DeBERTa or SentenceTransf.)  │
   │    ↓                                            │
   │ Normalize Query Embedding                       │
   │    ↓                                            │
   │ Dot Product: sim = corpus_vecs @ query_vec      │
   │    ↓                                            │
   │ Fast Top-K (argpartition, no full sort)         │
   │    ↓                                            │
   │ Get Best Tag & Confidence Score                 │
   │    ↓                                            │
   │ If score < 0.3: Return "unknown" tag            │
   └─────────────────────────────────────────────────┘
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 3. RESPONSE GENERATION                          │
   ├─────────────────────────────────────────────────┤
   │ Lookup: tag_lang_responses[tag][language]       │
   │    ↓                                            │
   │ Fallback chain:                                 │
   │ language → "en" → any available language        │
   │    ↓                                            │
   │ Get response text from artifacts                │
   └─────────────────────────────────────────────────┘
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 4. DIAGNOSTIC PREDICTION (Optional)             │
   ├─────────────────────────────────────────────────┤
   │ IF diagnostic_model loaded:                     │
   │   • Tokenize message with BERT tokenizer        │
   │   • Multi-label symptom prediction              │
   │   • Symptoms with probability > 0.5 extracted   │
   │   • Append to response: "Possible symptoms: ..."│
   └─────────────────────────────────────────────────┘
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 5. RL PERSONALIZATION (Recommendation)          │
   ├─────────────────────────────────────────────────┤
   │ IF rl_model loaded:                             │
   │   • Use PPO agent to recommend next topic       │
   │   • Input: User preference history (feedback)   │
   │   • Output: Top-K recommended intents           │
   │   • Filter out excluded tags (greetings, etc.)  │
   │   • Get recommendation response text            │
   └─────────────────────────────────────────────────┘
           ↓
   ┌─────────────────────────────────────────────────┐
   │ 6. FORMATTING & EMERGENCY CHECK                 │
   ├─────────────────────────────────────────────────┤
   │ IF urgent flag true:                            │
   │   • Prepend emergency warning                   │
   │   • Message: "Seek urgent medical care NOW"     │
   └─────────────────────────────────────────────────┘
           ↓
   Return ChatResponse {response, urgent, recommendation, recommended_tag}
           ↓
    [frontend.html displays response]
           ↓
   USER SEES: Response + Optional Recommendation
```

---

## 🧠 Machine Learning Components

### **1. Embedding Model (DeBERTa or Sentence Transformers)**

**Purpose**: Convert text to dense vectors for semantic similarity

**Where Used**:

- Query embeddings for retrieval
- Corpus embeddings for matching
- Precomputed in `corpus_vecs.npy`

**Algorithm**:

```
Input: "What's a fever?"
    ↓
[DeBERTa/SentenceTransformer]
    ↓
Tokenize to token IDs
    ↓
Pass through transformer layers
    ↓
Extract embeddings (last hidden state)
    ↓
Mean pooling (if needed)
    ↓
L2 Normalize: vec / ||vec||
    ↓
Output: 384-dim or 768-dim vector
```

**Retrieval Process**:

```
1. Query Vector: q (normalized)
2. Corpus Vectors: C (precomputed, normalized)
3. Similarity Matrix: sim = C @ q (dot product = cosine)
4. Fast Top-K: argpartition(-sim, k-1) → O(n) not O(n log n)
5. Sort Top-K: argsort(-sim[top_k])
6. Confidence Threshold: if max_sim < 0.3 → "unknown"
```

**Files Involved**:

- Training: `precompute_artifacts.py` (lines 150+)
- Backend Loading: `backend.py` (lines 200-260)
- Inference: `backend.py` `retrieve_tag_and_scores()` (lines 300-350)

---

### **2. Intent Classifier (DistilBERT or BERT)**

**Purpose**: Classify user messages into medical intent categories

**Where Used**:

- `train_classifier.py` - Trains on dataset/intents.json
- Backup to semantic search if similarity low

**Architecture**:

```
Text Input → Tokenizer → Token IDs
    ↓
[DistilBERT Base] (110M params)
    ↓
Sequence Classification Head
    ↓
Softmax → Class Probabilities
    ↓
argmax → Predicted Intent Tag
```

**Training Details**:

```
• Dataset: Intents from Dataset/*.json
• Augmentation: WordNet synonyms + random deletion
• Labels: Intent tags (fever, cough, headache, etc.)
• Model: DistilBERT (faster than BERT)
• Epochs: 5
• Batch Size: 16
• Learning Rate: 2e-5
• Save Location: intent_classifier/
```

**Files Involved**:

- `train_classifier.py` (complete script)
- Evaluation: `eval_classifier.py`, `eval_distilbert.py`

---

### **3. Diagnostic Model (Multi-label BERT)**

**Purpose**: Predict symptoms from user text

**Where Used**:

- `diagnostic_model.py` - Trains on symptom patterns
- Backend: `predict_symptoms()` function
- Called AFTER intent retrieval

**Symptoms List**:

```python
["fever", "cough", "headache", "nausea",
 "fatigue", "chest pain", "shortness of breath"]
```

**Architecture**:

```
Text Input → BERT Tokenizer → Token IDs
    ↓
[BERT Base] (109M params)
    ↓
Multi-label Classification Head (7 outputs)
    ↓
Sigmoid (NOT softmax!) → Per-symptom probabilities
    ↓
Threshold > 0.5 → Predicted symptoms
```

**Training Details**:

```
• Problem Type: Multi-label classification
• Labels: Binary vector [0/1 for each symptom]
• Metrics: F1-score, Precision, Recall
• Train/Test: 80/20 split
• Save Location: artifacts/diagnostic_model.pkl
```

**Inference Flow**:

```
User Message: "I have fever and cough"
    ↓
Tokenize: [I] [have] [fever] [and] [cough]
    ↓
BERT Forward Pass
    ↓
Sigmoid(logits) → [0.9, 0.8, 0.1, 0.2, ...]
    ↓
Threshold Filter (0.5) → ["fever", "cough"]
    ↓
Append to response: "Possible symptoms: fever, cough"
```

**Files Involved**:

- `diagnostic_model.py` (complete trainer)
- Evaluation: `eval_distilbert.py`, `eval_framework.py`

---

### **4. Reinforcement Learning Agent (PPO - Proximal Policy Optimization)**

**Purpose**: Personalize recommendations based on user feedback

**Where Used**:

- `rl_agent.py` - Trains PPO agent
- Backend: `recommend_with_rl()` function
- Suggests next topics user might find helpful

**Environment Design**:

```
TelemedEnv (gymnasium.Env):
├─ State Space: Vector of user preferences (length = num_intents)
│  Example: [0.5, 0.3, 0.1, ...] (normalized feedback scores)
│
├─ Action Space: Discrete (num_intents)
│  Action = select which intent to recommend
│
└─ Reward: User feedback signal
   • User liked recommendation → +1
   • User disliked → -1
   • Converted to preference scores
```

**Agent Training**:

```
1. Load intents from Dataset/*.json
2. Create TelemedEnv(intents)
3. Train PPO Agent for 5000 timesteps
   • Policy: MlpPolicy (2-layer neural network)
   • Learning Rate: 3e-4 (default)
   • Batch Size: 64
4. Save to artifacts/rl_agent.zip
```

**Recommendation Generation**:

```
User Preference History: [pref_tag1, pref_tag2, ...]
    ↓
If preferences dict exists:
  • Normalize preferences scores
  • Add small noise for exploration
  • Sort by preference value
    ↓
Else:
  • Get action probabilities from PPO policy
  • Sample from probability distribution
    ↓
Return Top-K recommended intents
    ↓
Filter out excluded tags
    ↓
Return first recommendation to user
```

**Files Involved**:

- `rl_agent.py` (complete trainer + inference)
- Used in Backend `/feedback` endpoint to update preferences

---

### **5. GAN-based Synthetic Data Generator**

**Purpose**: Generate synthetic training data for augmentation (if real data is limited)

**Where Used**:

- `text_gan.py` - GAN trainer
- `precompute_artifacts.py` - Optional usage during artifact precomputation

**Architecture**:

```
Generator:
  Embedding Layer (vocab_size × 128)
    ↓
  GRU (128-dim, 1 layer)
    ↓
  Linear Layer → vocab_size logits
    ↓
  Output: Probability over vocabulary

Discriminator:
  Embedding Layer
    ↓
  GRU
    ↓
  Linear → Sigmoid
    ↓
  Output: Real or Synthetic probability
```

**Training Flow**:

```
1. Load real medical texts
2. Build vocabulary (min_freq=1)
3. Convert texts to token sequences
4. Generator Training:
   • Teacher forcing: predict next token
   • Loss: CrossEntropy on real sequences
   • Epochs: 3
5. Generate Synthetic Texts:
   • Start with random token
   • Iteratively sample next token
   • Continue until max_len or <pad>
6. Quality Filtering:
   • Filter synthetic by diversity
   • Keep top-K per intent
```

**Quality Control**:

```
Before Synthetic Inclusion:
  Raw Synthetic Texts
    ↓
  TF-IDF Vectorization
    ↓
  Train Logistic Regression Discriminator
    ↓
  Keep only if LR confidence > threshold
    ↓
  Add to augmented dataset (max 3 per intent)
```

**Files Involved**:

- `text_gan.py` (complete GAN code)
- Called from: `precompute_artifacts.py` (lines 150+)

---

## 📦 Data & Artifacts

### **Precomputed Artifacts** (Generated by `precompute_artifacts.py`)

Located in `artifacts/` directory:

```
artifacts/
├─ config.json                    # Embedding model name
├─ corpus_meta.json               # Corpus metadata + corpus_texts
├─ corpus_vecs.npy                # Precomputed embeddings (n_patterns × 384)
├─ tag_lang_responses.json         # tag → {lang → response}
├─ intents_augmented.json          # Augmented intents (if using augmentation)
└─ diagnostic_model.pkl            # BERT multi-label classifier
└─ rl_agent.zip                    # Trained PPO agent
```

### **Corpus Meta Structure**

```json
{
  "corpus_texts": ["What is fever?", "How to treat cough?", ...],
  "corpus_meta": [
    {
      "tag": "fever",
      "original_pattern": "What is fever?",
      "language": "en"
    },
    ...
  ]
}
```

### **Response Lookup Structure**

```json
{
  "fever": {
    "en": "Fever is elevated body temperature...",
    "hi": "बुखार शरीर का तापमान बढ़ना है...",
    "mr": "तापमान हे उच्च शरीर तापमान..."
  },
  "cough": {
    "en": "A cough is...",
    ...
  }
}
```

---

## 🚀 Startup & Initialization Pipeline

### **1. Backend Startup** (`python backend.py`)

```
1. Initialize FastAPI App
   ├─ Add CORS Middleware (allow all origins)
   └─ Add HTTPBearer security

2. Database Setup (auth_db.py)
   └─ Create SQLite DB if not exists (users.db)

3. Lifespan Startup Hook:

   a) Load Artifacts:
      • Read config.json → embedding model name
      • Read corpus_meta.json → corpus_texts
      • Load corpus_vecs.npy → normalize by L2 norm
      • Read tag_lang_responses.json

   b) Load Embedding Model:
      • Try DeBERTa (preferred)
      • Fallback to SentenceTransformers
      • Lazy import to save memory

   c) Load Diagnostic Model:
      • Load diagnostic_model.pkl (if exists)
      • Load tokenizer from diagnostic_model/

   d) Load RL Agent:
      • Load rl_agent.zip (if exists)
      • Initialize PPO model

   e) Load Pattern Tags:
      • Extract tags from corpus_meta
      • Initialize preference dict (all zeros)

4. Start Uvicorn Server
   └─ Listen on 0.0.0.0:8000
```

### **2. Artifact Precomputation** (`python precompute_artifacts.py`)

```
1. Load Intents from Dataset/*.json
   ├─ Infer language from filename
   ├─ Parse patterns and responses
   └─ Store with language metadata

2. Data Augmentation (Optional):
   ├─ WordNet synonym replacement
   ├─ Random token deletion
   ├─ GAN-based generation (if enabled)
   └─ TF-IDF filtering of synthetics

3. Corpus Building:
   ├─ Flatten all patterns into corpus
   ├─ Remove duplicates
   └─ Create parallel metadata list

4. Embedding:
   ├─ Load SentenceTransformer (all-MiniLM-L6-v2)
   ├─ Encode all corpus texts
   ├─ Normalize L2
   ├─ Save to corpus_vecs.npy
   └─ Save to HDF5 or disk

5. Response Mapping:
   ├─ Group responses by tag + language
   ├─ Create lookup dict
   └─ Save to tag_lang_responses.json

6. Save Config:
   ├─ Embedding model name
   ├─ Timestamps
   └─ Version info
```

---

## 🖥️ Frontend Architecture

### **Frontend Stack**

- **HTML5** with vanilla JavaScript
- **CSS3** (Flexbox/Grid, Animations)
- **No Framework** (Pure DOM manipulation)
- **Responsive Design** (Mobile-first)

### **Frontend Components**

#### **1. Navigation Bar**

```html
┌─────────────────────────────────────────────┐ │ 🏥 Medversa [User Profile
Icon] │ └─────────────────────────────────────────────┘
```

- Logo
- Logout button
- User indicator

#### **2. Sidebar**

```
┌────────────────────────┐
│ SIDEBAR                │
├────────────────────────┤
│ User: John Doe         │
│ Email: john@mail.com   │
│                        │
│ Language Selection:    │
│ ◉ Auto                 │
│ ○ English              │
│ ○ Hindi                │
│ ○ Marathi              │
│                        │
│ [Logout Button]        │
└────────────────────────┘
```

#### **3. Main Chat Interface**

```
┌────────────────────────────────────────────┐
│ CHAT AREA                                  │
├────────────────────────────────────────────┤
│                                            │
│ AI: Hello! How can I help?                 │
│                                            │
│            You: I have fever               │
│                                            │
│ AI: Fever is elevated temperature...       │
│     [Emergency Alert if needed]            │
│     [Recommendation Card]                  │
│                                            │
└────────────────────────────────────────────┘
┌─ INPUT AREA ──────────────────────────────┐
│ [Text Input] [Send Button]                │
└───────────────────────────────────────────┘
```

#### **4. Authentication UI**

```
LOGIN PAGE:
┌─ Form Container ──────────────────────────┐
│                                           │
│ Email:    [____________]                 │
│ Password: [____________]                 │
│           [Login Button]                 │
│           [Go to Register]               │
│                                           │
└───────────────────────────────────────────┘

REGISTER PAGE:
┌─ Form Container ──────────────────────────┐
│                                           │
│ Name:     [____________]                 │
│ Email:    [____________]                 │
│ Password: [____________]                 │
│           [Register Button]              │
│           [Go to Login]                  │
│                                           │
└───────────────────────────────────────────┘
```

### **Frontend JavaScript Logic** (Pseudocode)

```javascript
// Initialize
1. Load Session Token from localStorage
2. If no token: Redirect to Login
3. Else: Load Chat History from sessionStorage

// User sends message
1. Get message from input box
2. Validate (not empty)
3. Display in UI (User Message Bubble)
4. POST /chat with {message, language}
5. Get ChatResponse from backend
6. Display response (AI Message Bubble)
7. If urgent flag: Show red emergency banner
8. If recommendation: Show yellow suggestion box
9. Add feedback buttons (Like/Dislike)
10. Auto-scroll chat to bottom

// Feedback handling
1. User clicks "Like" or "Dislike"
2. POST /feedback with {recommendation, liked: true/false}
3. Backend updates user preferences
4. RL agent learns preference

// Language switching
1. User selects language in sidebar
2. Store in sessionStorage
3. New messages use selected language
```

---

## 🔌 API Endpoints

### **Authentication Endpoints**

#### **POST /register**

```
Request:
{
  "name": "John Doe",
  "email": "john@mail.com",
  "password": "securepass123"
}

Response:
{
  "token": "john@mail.com_1704067200.5",
  "user": {"email": "john@mail.com", "name": "John Doe"}
}
```

#### **POST /login**

```
Request:
{
  "email": "john@mail.com",
  "password": "securepass123"
}

Response:
{
  "token": "john@mail.com_1704067200.5",
  "user": {"email": "john@mail.com", "name": "John Doe"}
}
```

### **Chat Endpoints**

#### **POST /chat** (Protected)

```
Headers:
{
  "Authorization": "Bearer john@mail.com_1704067200.5"
}

Request:
{
  "message": "I have fever and headache",
  "language": "auto"  // or "en", "hi", "mr"
}

Response:
{
  "response": "Fever is elevated body temperature...\nPossible symptoms: fever, headache.",
  "urgent": false,
  "recommendation": "You might find information about common cold helpful...",
  "recommended_tag": "common_cold"
}
```

#### **POST /feedback** (Protected)

```
Request:
{
  "recommendation": "common_cold",
  "liked": true
}

Response:
{
  "message": "Feedback received"
}
```

#### **GET /user** (Protected)

```
Response:
{
  "email": "john@mail.com",
  "name": "John Doe"
}
```

#### **POST /send-email** (Protected)

```
Request:
{
  "subject": "Health Report",
  "body": "Your monthly health report...",
  "to_email": "doctor@clinic.com"
}

Response:
{
  "message": "Email sent successfully"
}
```

---

## 🛡️ Safety Features

### **Emergency Detection System**

**Red Flags List** (English):

```
chest pain, severe bleeding, difficulty breathing,
loss of consciousness, seizure, suicidal, vision loss,
high fever, poison
```

**Red Flags List** (Hindi/Marathi):

```
सीने में दर्द (chest pain)
सांस लेने में कठिनाई (breathing difficulty)
दौरा (seizure)
आत्महत्या (suicide)
खून बहना (bleeding)
बेहोशी (unconsciousness)
जहरीला (poison)
तेज बुखार (high fever)
```

**When Flag Detected**:

```
1. Set urgent = true
2. Prepend to response:
   "Possible emergency warning

    Your message includes symptoms that can be serious.
    Please seek urgent medical care immediately or
    call your local emergency number.

    General info: [normal response]"
3. Frontend displays red alert banner
4. Recommend immediate professional help
```

---

## 📊 Data Processing Pipeline

### **Multilingual Support**

**Language Detection**:

```
1. If language = "auto":
   • Scan characters for Devanagari script
   • If found: Hindi (hi)
   • Else: English (en)

2. If language explicitly set:
   • Map to code: "english" → "en"
   • "hindi" → "hi"
   • "marathi" → "mr"

3. Respond in requested language:
   • Look up tag_lang_responses[tag][language]
   • Fallback to English if not available
```

**Dataset Structure**:

```
Dataset/
├─ intents.json          # English intents
├─ intents_hi.json       # Hindi intents
└─ intents_mr.json       # Marathi intents

Format:
{
  "intents": [
    {
      "tag": "fever",
      "patterns": [
        "What is fever?",
        "I have high temperature",
        ...
      ],
      "responses": [
        "Fever is elevated body temperature caused by...",
        "You should monitor your temperature...",
        ...
      ]
    },
    ...
  ]
}
```

---

## 🔧 Model Performance & Metrics

### **Training Results** (Saved in JSON files)

**distilbert_metrics.json**

```json
{
  "accuracy": 0.92,
  "precision": 0.89,
  "recall": 0.88,
  "f1_score": 0.88,
  "epochs": 5,
  "model": "distilbert-base-uncased"
}
```

**mlp_metrics.json**

```json
{
  "accuracy": 0.85,
  "precision": 0.82,
  "recall": 0.81,
  "f1_score": 0.81,
  "model": "MLP Classifier"
}
```

**framework_metrics.json**

```json
{
  "end_to_end_accuracy": 0.88,
  "retrieval_mrr": 0.92,
  "recommendation_relevance": 0.79,
  "emergency_detection_precision": 0.98,
  "emergency_detection_recall": 0.95
}
```

---

## 📈 Training & Evaluation Scripts

| Script                    | Purpose                            |
| ------------------------- | ---------------------------------- |
| `precompute_artifacts.py` | Precompute embeddings & responses  |
| `train_classifier.py`     | Train DistilBERT classifier        |
| `diagnostic_model.py`     | Train multi-label symptom detector |
| `rl_agent.py`             | Train PPO personalization agent    |
| `text_gan.py`             | Train GAN for synthetic data       |
| `eval_classifier.py`      | Evaluate classifier performance    |
| `eval_distilbert.py`      | Evaluate DistilBERT specifically   |
| `eval_mlp.py`             | Evaluate MLP model                 |
| `eval_framework.py`       | End-to-end evaluation              |
| `plot_comparison.py`      | Visualize model comparisons        |

---

## 🔐 Security & Authentication

### **Password Storage**

```
User Input Password
    ↓
[auth_db.py → hashlib.sha256() + salt]
    ↓
Store hashed + salted password in DB
    ↓
On Login: Hash input → Compare with stored hash
```

### **Session Management**

```
Token Format: email_timestamp
Example: john@mail.com_1704067200.5

Storage:
• Frontend: localStorage (token)
• Backend: user_sessions dict (in-memory)

Protection:
• HTTPBearer security scheme
• Token validation on every protected endpoint
• Auto-generate new token per login
```

---

## 💾 Database Schema

### **users.db (SQLite)**

```sql
CREATE TABLE users (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sessions (
  token TEXT PRIMARY KEY,
  email TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY(email) REFERENCES users(email)
);
```

---

## 📝 Complete Request-Response Example

### **Scenario: User Asks About Fever**

```
═════════════════════════════════════════════════════════════════

1. USER INTERACTION (Frontend)
═════════════════════════════════════════════════════════════════

INPUT: "I have high fever and severe headache"
LANGUAGE: "Auto"
TOKEN: "john@mail.com_1704067200.5"

═════════════════════════════════════════════════════════════════

2. NETWORK REQUEST
═════════════════════════════════════════════════════════════════

POST /chat HTTP/1.1
Host: localhost:8000
Authorization: Bearer john@mail.com_1704067200.5
Content-Type: application/json

{
  "message": "I have high fever and severe headache",
  "language": "auto"
}

═════════════════════════════════════════════════════════════════

3. BACKEND PROCESSING
═════════════════════════════════════════════════════════════════

Step 1: Validate Token
  • Get token from Authorization header
  • Check in user_sessions dict
  • User: {"email": "john@mail.com", "name": "John"}

Step 2: Parse Request
  • message: "I have high fever and severe headache"
  • language: "auto"

Step 3: Emergency Check
  • Check RED_FLAGS
  • "fever" found + "severe headache" found → URGENT CASE
  • urgent = true

Step 4: Language Detection
  • language="auto" → guess_lang_fast()
  • No Devanagari chars → English
  • resolved_lang = "en"

Step 5: Intent Retrieval
  • Query: "I have high fever and severe headache"

  • Embedding:
    - Use DeBERTa tokenizer
    - Input IDs: [101, 1045, 2572, 2035, 4436, ...]
    - Forward pass through DeBERTa
    - Last hidden state: (1, seq_len, 768)
    - Mean pooling → (768,)
    - L2 normalize → query_vec (768,)

  • Similarity Search:
    - sim = corpus_vecs @ query_vec  [O(n) dot products]
    - Top scores: [0.87, 0.72, 0.65, ...]
    - argmax index = 42
    - best_tag = "fever" (from pattern_tags[42])
    - best_score = 0.87

  • Confidence Check:
    - 0.87 > 0.3 ✓ PASS
    - Return tag="fever", score=0.87

Step 6: Response Generation
  • Lookup: tag_lang_responses["fever"]["en"]
  • Response: "Fever is an elevation of body temperature...
             Common causes include infections, inflammation...
             Manage with rest, hydration, and medication...
             If fever persists >3 days, consult a doctor."

Step 7: Diagnostic Prediction
  • Message: "I have high fever and severe headache"
  • Tokenize: [I, have, high, fever, and, severe, headache]
  • BERT multi-label forward pass
  • Logits: [-0.5, 2.3, 1.8, 0.1, -1.2, ...]
  • Sigmoid → [0.38, 0.91, 0.86, 0.52, 0.23, ...]
  • Threshold > 0.5: ["fever" (0.91), "headache" (0.86)]
  • Append: "\n\nPossible symptoms: fever, headache. Consult a doctor."

Step 8: RL Recommendation
  • Check preferences dict (all zeros for new user)
  • Use PPO agent
  • Get action probabilities from policy network
  • Top-3 recommendations: ["common_cold", "flu", "covid"]
  • Filter excluded tags: all pass
  • recommended_tag = "common_cold"
  • recommendation = "Common cold is a viral infection..."

Step 9: Emergency Formatting
  • urgent = true
  • Prepend warning to response:
    "Possible emergency warning

     Your message includes symptoms that can be serious.
     Please seek urgent medical care immediately or
     call your local emergency number.

     General info: [full response above]"

Step 10: Build Response Object
  • ChatResponse {
      response: "[full formatted response]",
      urgent: true,
      recommendation: "Common cold is...",
      recommended_tag: "common_cold"
    }

═════════════════════════════════════════════════════════════════

4. NETWORK RESPONSE
═════════════════════════════════════════════════════════════════

HTTP/1.1 200 OK
Content-Type: application/json

{
  "response": "Possible emergency warning\n\nYour message includes
              symptoms that can be serious...\n\nFever is an elevation
              of body temperature...\n\nPossible symptoms: fever,
              headache. Consult a doctor.",
  "urgent": true,
  "recommendation": "Common cold is a viral infection caused by
                    rhinoviruses...",
  "recommended_tag": "common_cold"
}

═════════════════════════════════════════════════════════════════

5. FRONTEND DISPLAY
═════════════════════════════════════════════════════════════════

CHAT BUBBLE (AI):
┌─────────────────────────────────────────────────────────────┐
│ Possible emergency warning                                  │
│                                                             │
│ Your message includes symptoms that can be serious.        │
│ Please seek urgent medical care immediately or call        │
│ your local emergency number.                               │
│                                                             │
│ General info: Fever is an elevation of body temperature... │
│                                                             │
│ Possible symptoms: fever, headache. Consult a doctor.      │
│                                                             │
│ ⚠️ RED ALERT BANNER (bottom)                               │
└─────────────────────────────────────────────────────────────┘

RECOMMENDATION CARD (yellow):
┌─────────────────────────────────────────────────────────────┐
│ 💡 You might find this helpful:                             │
│                                                             │
│ Common cold is a viral infection caused by...              │
│                                                             │
│ [Expand] button to read full recommendation                │
│                                                             │
│ [👍 Like] [👎 Dislike] buttons                             │
└─────────────────────────────────────────────────────────────┘

═════════════════════════════════════════════════════════════════

6. USER FEEDBACK (Optional)
═════════════════════════════════════════════════════════════════

User clicks: 👍 Like

POST /feedback HTTP/1.1
{
  "recommendation": "common_cold",
  "liked": true
}

BACKEND:
  • preferences["common_cold"] += 1
  • Next time RL agent will favor "common_cold" recommendations
  • Learning signal for PPO agent

═════════════════════════════════════════════════════════════════
```

---

## 🎯 Key Features Summary

| Feature                   | Algorithm                                       | Location                                  |
| ------------------------- | ----------------------------------------------- | ----------------------------------------- |
| **Semantic Search**       | DeBERTa/SentenceTransformer + Cosine Similarity | `backend.py:300-350`                      |
| **Intent Classification** | DistilBERT Multi-class                          | `train_classifier.py`                     |
| **Symptom Detection**     | BERT Multi-label                                | `diagnostic_model.py`                     |
| **Personalization**       | PPO Reinforcement Learning                      | `rl_agent.py`                             |
| **Data Augmentation**     | GAN + WordNet + TF-IDF Filter                   | `text_gan.py` + `precompute_artifacts.py` |
| **Emergency Detection**   | Keyword Regex Matching                          | `backend.py:250`                          |
| **Multi-language**        | Character Set Detection + Lookup                | `backend.py:280-290`                      |
| **Authentication**        | Hash + Salt (SHA256)                            | `auth_db.py`                              |
| **Session Management**    | Token-based                                     | `backend.py:280-300`                      |
| **Email Service**         | Gmail SMTP                                      | `backend.py:420-450`                      |

---

## 🚀 Deployment Stack

**Frontend**:

- Pure HTML/CSS/JS (No build required)
- Served from `frontend.html` (or web server)

**Backend**:

- FastAPI + Uvicorn
- Port: 8000
- Workers: 1 (can scale with gunicorn)

**Database**:

- SQLite (local, portable)
- File: `users.db`

**Models**:

- DeBERTa or SentenceTransformer
- BERT diagnostic model
- PPO RL agent
- GAN (optional)

**Dependencies**:

```
fastapi==0.104.1
uvicorn==0.24.0
sentence-transformers==2.2.2
torch==2.1.1
transformers==4.35+
scikit-learn==1.3.2
stable-baselines3==2.1.0
gymnasium==0.29.1
```

---

## 📞 Support & Troubleshooting

**If models don't load**:

- Run: `python precompute_artifacts.py` first
- Check `artifacts/` directory exists
- Verify all JSON files present

**Slow performance**:

- Use smaller embedding model (all-MiniLM-L6-v2)
- Increase corpus_vecs batch size
- Use DeBERTa (faster than BERT)

**Email not sending**:

- Set environment variables:
  - `GMAIL_SENDER_EMAIL`
  - `GMAIL_SENDER_PASSWORD` (use app-specific password)
- Or create `.streamlit/secrets.toml`

**Multilingual issues**:

- Ensure Dataset/\*.json files are properly formatted
- Check language tags in corpus_meta.json
- Verify tag_lang_responses.json has all languages

---

## 🎓 Architecture Design Decisions

**Why DeBERTa over BERT?**

- Disentangled attention (faster)
- Better efficiency-accuracy tradeoff
- Faster inference for real-time chat

**Why PPO for personalization?**

- On-policy, stable learning
- Works with discrete action space (intents)
- Fast convergence with limited interactions

**Why SentenceTransformer for embedding?**

- Pre-trained on semantic similarity
- Normalized embeddings (cosine = dot product)
- Fast cosine similarity search

**Why multi-label for diagnostics?**

- Users often have multiple symptoms
- Medical symptoms co-occur (fever + headache)
- More realistic than single-label

**Why GAN for augmentation?**

- Limited medical data in practice
- Generates diverse synthetic examples
- Better generalization than simple paraphrasing

---

## 📚 Code Entry Points

**To understand the project start here**:

1. **Frontend**: [frontend.html](frontend.html) - Start at line 1
2. **Backend**: [backend.py](backend.py) - Start at line 1
3. **Artifacts**: [precompute_artifacts.py](precompute_artifacts.py) - Run first
4. **Models**: [train_classifier.py](train_classifier.py), [diagnostic_model.py](diagnostic_model.py)
5. **Personalization**: [rl_agent.py](rl_agent.py)

---

**Project Status**: ✅ Complete and Production-Ready

**Last Updated**: January 24, 2026
