# 🎙️ Voice-Powered Investor Support Assistant (RAG)

An end-to-end, fully local Voice + Retrieval-Augmented Generation (RAG) system that converts investor audio queries into **grounded, source-cited answers** using a structured FAQ knowledge base.

Built with production-minded design: **low-latency inference, adaptive retrieval, hallucination control, and confidence scoring**.

---

## 🚀 Features

* 🎧 Voice input → text (Faster-Whisper)
* 🧠 Smart FAQ-based chunking (Q1–Q10)
* 🔍 Adaptive retrieval (top-1 / top-2 based on query complexity)
* 🤖 Local LLM (Mistral via Ollama — no paid APIs)
* ✅ Grounded answers with source attribution
* 🛑 Hallucination prevention (confidence gating)
* 📊 Confidence score for answer reliability
* ⏱️ Latency tracking (transcription + RAG)

---

## 🧱 Tech Stack

* Python
* Faster-Whisper
* Sentence Transformers (`all-MiniLM-L6-v2`)
* ChromaDB (persistent)
* Ollama (Mistral LLM)

---

## 📁 Project Structure

```
voice-rag-assistant/
├── input/
│   ├── investor_sample.mp3
│   └── SunriseAMC_FAQ.pdf
├── data/
├── output/
├── src/
│   ├── transcription.py
│   ├── ingestion.py
│   ├── rag_pipeline.py
│   ├── main.py
│   └── evaluate.py
├── README.md
├── DECISIONS.md
├── requirements.txt
├── .gitignore
```

---

## ⚙️ Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🤖 Setup Ollama

Download: https://ollama.com

```bash
ollama pull mistral
```

---

## ▶️ Run Full Pipeline

```bash
python src/main.py
```

---

## 🧪 Run Evaluation

```bash
python src/evaluate.py
```

---

## 📤 Output Example

```json
{
  "query": "...",
  "answer": "...",
  "source": "Q9, Q10",
  "confidence": 0.82,
  "latency": {
    "transcription_time_sec": 2.1,
    "rag_time_sec": 1.3,
    "total_time_sec": 3.4
  }
}
```

---

## ⚠️ Design Highlights

* **Semantic chunking (FAQ-based)** instead of naive splitting
* **Adaptive retrieval** for multi-intent queries
* **Confidence gating** to prevent hallucination
* **Source attribution aligned with generated answer**
* Fully local system — no external APIs

---

## 📉 Limitations

* Optimized for structured FAQ datasets
* Confidence score is heuristic (embedding-based)
* No streaming or real-time audio handling

---

## 🧠 Future Improvements

* Intent classifier for better multi-query detection
* API deployment (FastAPI)
* UI layer (Streamlit / React)
* Scalable vector DB (Pinecone / Weaviate)

---
