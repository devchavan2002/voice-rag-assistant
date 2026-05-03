import time
import json
import os
import math


from transcription import transcribe_audio
from rag_pipeline import retrieve_context, generate_answer, get_collection
from sentence_transformers import SentenceTransformer

def is_multi_intent(query: str) -> bool:
    query_lower = query.lower()

    # simple heuristics
    if " and " in query_lower:
        return True

    # multiple question marks (rare but good signal)
    if query.count("?") > 1:
        return True

    return False


def run_pipeline():
    start_time = time.time()

    audio_path = "input/investor_sample.mp3"
    transcript_output = "output/transcript.json"
    final_output = "output/final_answer.json"

    # Step 1 — Transcription
    t1 = time.time()
    print("[PIPELINE] Step 1: Transcription...")
    transcript_data = transcribe_audio(audio_path, transcript_output)
    t2 = time.time()

    query = transcript_data["full_transcript"]
    if not query.strip():
        print("[ERROR] Empty transcript")
        return
    print(f"[PIPELINE] Query: {query}")

    # Step 2 — RAG
    print("[PIPELINE] Step 2: Retrieval + Generation...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    collection = get_collection()

    # docs, metas, distances = retrieve_context(query, collection, embed_model)

    
    top_k = 2 if is_multi_intent(query) else 1
    docs, metas, distances = retrieve_context(query, collection, embed_model, top_k=top_k)

    confidence = round(math.exp(-distances[0]), 2)

    if confidence < 0.35:
        t3 = time.time()

        final_result = {
            "query": query,
            "answer": "Sorry, I couldn't find this in the FAQ.",
            "source": "Not found",
            "confidence": confidence,
            "latency": {
                "transcription_time_sec": round(t2 - t1, 2),
                "rag_time_sec": round(t3 - t2, 2),
                "total_time_sec": round(t3 - start_time, 2)
            }
        }
        result = generate_answer(query, docs, metas)
    # t3 = time.time()

    # Step 3 — Save output
        os.makedirs("output", exist_ok=True)
        with open(final_output, "w", encoding="utf-8") as f:
            json.dump(final_result, f, indent=4)

        print("\n===== FINAL PIPELINE OUTPUT =====")
        print(json.dumps(final_result, indent=4))
        return

    result = generate_answer(query, docs, metas)
    t3 = time.time()


if __name__ == "__main__":
    run_pipeline()