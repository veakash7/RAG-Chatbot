# Local RAG Chatbot

Production-style local RAG chatbot using:

- Flask
- LangChain
- Ollama
- ChromaDB
- HuggingFace Embeddings

## Features

- Local LLM inference
- Retrieval-Augmented Generation (RAG)
- PDF/TXT/CSV ingestion
- Website ingestion
- Streaming responses
- Conversation memory
- Similarity filtering
- Source attribution

---

# Tech Stack

- Python
- Flask
- LangChain
- ChromaDB
- Ollama
- HuggingFace
- Sentence Transformers

---

# Architecture

```text
User
 ↓
Flask API
 ↓
Query Router
 ├── Direct LLM
 └── RAG Pipeline
        ↓
   ChromaDB Retriever
        ↓
      Ollama
```

---

# Installation

## 1. Install Ollama

Install:

https://ollama.com

Pull model:

```bash
ollama pull phi3
```

Run model:

```bash
ollama run phi3
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Run Application

```bash
python app.py
```

---

# API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/chat` | POST | Chat endpoint |
| `/upload-doc` | POST | Upload documents |
| `/upload-camera` | POST | Upload images |
| `/health` | GET | Health check |

---

# Future Improvements

- Hybrid Search
- Reranking
- OCR Support
- Async Ingestion
- Redis Cache
- Docker Deployment
- Kubernetes Deployment

---

# Interview Concepts Demonstrated

- RAG pipelines
- Embeddings
- Vector databases
- Semantic search
- Local LLM inference
- Prompt engineering
- Streaming responses
- Query routing
- Retrieval filtering