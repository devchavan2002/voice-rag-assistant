# DECISIONS.md

## 1. Model Selection

### Transcription

Used Faster-Whisper (base model, CPU int8)

* Balanced accuracy vs latency
* Works efficiently on 8GB RAM system
* Avoided GPU dependency for portability

### Embeddings

Used `all-MiniLM-L6-v2`

* Lightweight (~80MB)
* Fast CPU inference
* Good semantic similarity performance

### LLM

Used Mistral via Ollama

* Fully local inference (meets constraints)
* Lower latency vs larger models
* Strong instruction following

---

## 2. Chunking Strategy

Instead of naive character splitting:

* Used FAQ-based chunking (Q1–Q10)
* Each chunk = semantic unit
* Improves retrieval precision
* Prevents context mixing

---

## 3. Retrieval Strategy

Implemented **adaptive top-k retrieval**:

* top-1 for simple queries
* top-2 for multi-intent queries

This improves:

* Precision for simple queries
* Recall for complex queries

---

## 4. Hallucination Prevention

Multi-layer approach:

1. Prompt constraint (strict context-only answers)
2. Output validation (fallback detection)
3. Confidence gating (pre-LLM threshold)

This ensures:

* No external knowledge leakage
* No hallucinated answers

---

## 5. Confidence Scoring

Initial approach:

* Used raw distance → incorrect scaling

Final approach:

* Applied `exp(-distance)` transformation
* Produces bounded similarity score (0–1)

Used threshold (<0.35) to:

* Skip LLM for irrelevant queries
* Improve reliability

---

## 6. Trade-offs

* Chose smaller models for performance on limited hardware
* Avoided GPU setup complexity
* Used heuristic intent detection instead of ML classifier

---

## 7. Production Readiness

If scaled:

* Replace ChromaDB with distributed vector DB
* Add caching layer for embeddings
* Introduce API (FastAPI)
* Add monitoring (latency, accuracy)
* Improve intent detection using ML model

---

## 8. Edge Cases Handled

* Empty audio input
* Out-of-scope queries
* Low-confidence retrieval
* Multi-intent queries
* Source misalignment

---

## 9. Key Challenges Solved

* Incorrect confidence scoring → fixed using exponential mapping
* Hallucination for out-of-domain queries → solved with gating
* Noisy source attribution → filtered based on answer content
* Over-retrieval → solved with adaptive top-k

---
