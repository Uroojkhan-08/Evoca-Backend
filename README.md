# EVOCA Backend — Alzheimer's Memory Assistant

> Production-ready FastAPI backend implementing **Fig 5.1** and the second architectural diagram exactly.

---

## 📁 Complete File Structure

```
evoca-backend/
│
├── app/
│   ├── main.py                          ← FastAPI app, lifespan, routers
│   │
│   ├── core/
│   │   ├── config.py                    ← All settings (pydantic-settings)
│   │   ├── database.py                  ← Async SQLAlchemy engine + sessions
│   │   └── security.py                  ← JWT auth, password hashing
│   │
│   ├── models/
│   │   └── user.py                      ← ALL ORM models:
│   │                                       User, Memory, Person, PersonFace,
│   │                                       ChatMessage, MemoryResearch
│   │
│   ├── schemas/
│   │   └── schemas.py                   ← All Pydantic request/response schemas
│   │
│   ├── services/
│   │   ├── ai_pipeline.py               ← CORE: Whisper + Qwen + OpenCV/DeepFace
│   │   │                                   + EmbeddingService + MemoryPipeline
│   │   ├── chat_service.py              ← GPT-4o chatbot with RAG
│   │   ├── vector_db.py                 ← IrisDB / ChromaDB abstraction
│   │   └── storage_service.py           ← Local disk / AWS S3 uploads
│   │
│   ├── api/
│   │   └── routes/
│   │       ├── auth.py                  ← POST /auth/register, /login, GET /me
│   │       ├── memories.py              ← POST /memories/upload, CRUD, search
│   │       ├── people.py                ← CRUD + face registration + identify
│   │       └── chat_profile_research.py ← /chat, /profile, /research
│   │
│   └── workers/
│       ├── tasks.py                     ← Celery task definitions
│       └── _task_helpers.py             ← Async pipeline helpers for workers
│
├── tests/
│   └── test_api.py                      ← Integration tests
│
├── scripts/
│   └── init.sql                         ← DB initialization script
│
├── Dockerfile                           ← Multi-stage: api + worker
├── docker-compose.yml                   ← Full stack
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🏗️ Architecture (from diagrams)

```
User (Photos + Voice)
        │
        ├──────────────────────────────────────────────┐
        │                                              │
        ▼                                              ▼
┌──────────────────┐  ┌─────────────────┐  ┌──────────────────────┐
│ Face Detection & │  │ Image-to-Text   │  │  Speech-to-Text      │
│ Recognition      │  │ (Qwen VL)       │  │  (Whisper)           │
│ OpenCV + CNN     │  │                 │  │                      │
│ DeepFace/Facenet │  │ photo_summary   │  │  voice_transcript    │
└────────┬─────────┘  └────────┬────────┘  └──────────┬───────────┘
         │                     │                       │
         └─────────────────────┴───────────────────────┘
                               │
                        combined_text
                               │
                               ▼
                    ┌──────────────────────┐
                    │  OpenAI Embedding    │
                    │  text-embedding-3    │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Vector Database    │
                    │   IrisDB / ChromaDB  │
                    └──────┬───────┬───────┘
                           │       │
              ┌────────────┘       └────────────┐
              ▼                                 ▼
   ┌────────────────────┐           ┌────────────────────┐
   │    Memory DB       │           │    People DB        │
   │    (PostgreSQL)    │           │    (PostgreSQL)     │
   │  Daily summaries   │           │  Family/Friend info │
   │  photo_summary     │           │  Face embeddings    │
   │  voice_transcript  │           │  Interactions log   │
   └────────────────────┘           └────────────────────┘
              │                                 │
              └──────────────┬──────────────────┘
                             │
                             ▼
                  ┌────────────────────────┐
                  │  Chatbot (GPT-4o)      │
                  │  + Prompt Engineering  │
                  │  + RAG retrieval       │
                  └────────────────────────┘
                             │
                             ▼
              ┌──────────────────────────────┐
              │  Research Module             │
              │  Longitudinal Memory         │
              │  Degradation Analysis        │
              └──────────────────────────────┘
```

---

## 🚀 Quick Start

### Option A — Docker (recommended)

```bash
# 1. Clone and configure
cp .env.example .env
# Edit .env: add OPENAI_API_KEY, set SECRET_KEY

# 2. Start everything
docker compose up -d

# 3. Check logs
docker compose logs -f api

# API docs → http://localhost:8000/docs
# Flower  → http://localhost:5555
```

### Option B — Local Python

```bash
# 1. Create virtualenv
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start PostgreSQL + Redis (via Docker for convenience)
docker compose up -d postgres redis

# 4. Configure environment
cp .env.example .env
# Edit .env: DATABASE_URL, OPENAI_API_KEY, SECRET_KEY

# 5. Run the API
uvicorn app.main:app --reload

# 6. Run Celery worker (separate terminal)
celery -A app.workers.tasks.celery_app worker --loglevel=info
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/auth/register` | Register new patient account |
| POST | `/api/v1/auth/login` | Login, get JWT token |
| GET | `/api/v1/auth/me` | Get current user |
| **MEMORIES** | | |
| POST | `/api/v1/memories/upload` | Upload photo+audio → AI pipeline (async) |
| POST | `/api/v1/memories` | Create text-only memory |
| GET | `/api/v1/memories` | List all memories (paginated) |
| GET | `/api/v1/memories/{id}` | Get memory + processing status |
| PATCH | `/api/v1/memories/{id}` | Update memory |
| DELETE | `/api/v1/memories/{id}` | Delete memory |
| GET | `/api/v1/memories/search/semantic?q=...` | Semantic search |
| **PEOPLE** | | |
| POST | `/api/v1/people` | Add a person |
| GET | `/api/v1/people` | List all people |
| PATCH | `/api/v1/people/{id}` | Update person |
| DELETE | `/api/v1/people/{id}` | Remove person |
| POST | `/api/v1/people/{id}/photo` | Upload face photo |
| POST | `/api/v1/people/{id}/interactions` | Log an interaction |
| POST | `/api/v1/people/identify` | Who is in this photo? |
| **CHAT** | | |
| POST | `/api/v1/chat` | Send message → GPT-4o + RAG |
| GET | `/api/v1/chat/history` | Get conversation history |
| DELETE | `/api/v1/chat/history` | Clear history |
| **PROFILE** | | |
| GET | `/api/v1/profile` | Get full profile |
| PATCH | `/api/v1/profile` | Update profile/medical conditions |
| POST | `/api/v1/profile/photo` | Upload profile photo |
| **RESEARCH** | | |
| GET | `/api/v1/research` | Longitudinal analysis history |
| POST | `/api/v1/research/trigger` | Manual trigger |

---

## 🔄 Memory Upload Flow (Step-by-Step)

```
1. Frontend calls POST /memories/upload
   multipart/form-data: { title, description, photo, audio }

2. API saves files to S3/local storage

3. API creates Memory record:
   { id, user_id, title, photo_url, audio_url, status: "pending" }

4. API dispatches Celery task: process_memory_task.delay(memory_id)

5. API returns 202 Accepted + Memory object immediately

6. [Celery Worker — async]
   a. Face Detection (OpenCV) → find faces in photo
   b. Face Recognition (DeepFace/Facenet512) → match to known people
   c. Qwen VL → describe the photo ("A sunny beach with John and Mary...")
   d. Whisper → transcribe voice note
   e. Combine all text → embedding (OpenAI)
   f. Store embedding in IrisDB
   g. Update Memory record: status="complete", all AI fields filled

7. Frontend polls GET /memories/{id} until status="complete"
```

---

## 💬 Chatbot RAG Flow

```
User: "Who was at my birthday party?"

1. Embed question → [0.12, -0.34, ...] (1536-d vector)

2. Query IrisDB memories (cosine similarity):
   → "Birthday party memory: John, Sarah and Emily came.
      We had cake and played games."

3. Query IrisDB people:
   → "John Doe is a close friend..."
   → "Sarah Smith is your daughter..."

4. Build GPT-4o prompt:
   SYSTEM: You are EVOCA, memory assistant for Tejas...
   CONTEXT: [memory chunks] [people chunks]
   HISTORY: [last 10 messages]
   USER: "Who was at my birthday party?"

5. GPT-4o: "At your birthday party, John Doe, your close friend,
            Sarah, your daughter, and Emily were there.
            You had cake and played games together!"

6. Save both messages to DB
7. Return response to frontend
```

---

## 🔧 Integration with Frontend

```javascript
// Register
const res = await fetch('/api/v1/auth/register', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    full_name: 'Tejas Srikanth',
    email: 'tejas@example.com',
    password: 'securepassword'
  })
});
const { access_token } = await res.json();

// Upload memory
const form = new FormData();
form.append('title', 'Bali Vacation');
form.append('photo', photoFile);
form.append('audio', audioBlob, 'voice.webm');
await fetch('/api/v1/memories/upload', {
  method: 'POST',
  headers: { 'Authorization': `Bearer ${access_token}` },
  body: form
});

// Chat
const chat = await fetch('/api/v1/chat', {
  method: 'POST',
  headers: {
    'Authorization': `Bearer ${access_token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({ message: 'Who am I?' })
});
```
