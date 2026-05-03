import chromadb
from sentence_transformers import SentenceTransformer
import ollama
from sympy import re


def get_collection():
    client = chromadb.PersistentClient(path="data/chroma_db")
    return client.get_collection(name="faq_collection")


def retrieve_context(query, collection, model, top_k=2):
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return documents, metadatas, distances


def generate_answer(query, documents, metadatas):
    context = "\n\n".join(documents)

    prompt = f"""
You are a financial support assistant.

STRICT RULES:
- Answer ONLY using the provided context.
- Give a SHORT, direct answer (2–4 sentences max).
- Do NOT mention question numbers inside the answer.
- Do NOT say "based on context" or similar phrases.
- Do NOT explain where the answer came from.
- If the answer is not found, respond EXACTLY with:
"I don't know based on the provided information."

Context:
{context}

Question:
{query}

Answer (with source question number):
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    # answer = response["message"]["content"]
    answer = response["message"]["content"].strip()
    import re

    # Remove unwanted prefixes
    answer = answer.replace("Answer:", "").replace("Ans:", "").strip()

    # Remove "question X" mentions
    answer = re.sub(r"question\s*\d+", "", answer, flags=re.IGNORECASE)

    # Remove any leftover "source" mentions
    answer = re.sub(r"\(.*?source.*?\)", "", answer, flags=re.IGNORECASE)
    answer = re.sub(r"source\s*:\s*Q\d+(,\s*Q\d+)*", "", answer, flags=re.IGNORECASE)

    # Clean extra spaces
    answer = re.sub(r"\s+", " ", answer).strip()

    answer_lower = answer.lower()
    # if any(x in answer_lower for x in ["i don't know",
    #     "not available",
    #     "not provided",
    #     "not in the context",
    #     "outside the context",
    #     "not from the given context"
    # ]):

    if (
        "i don't know" in answer_lower
        or "not" in answer_lower and "context" in answer_lower
        or "not" in answer_lower and "provided" in answer_lower
    ):
        return {
            "answer": "Sorry, I couldn't find this in the FAQ.",
            "source": "Not found"
        }

    # Attach source (Q number)
    # sources = [meta["question"].split(".")[0] for meta in metadatas]
    # source_text = ", ".join(sources)

    # Extract unique sources in order
    # sources = []
    # for meta in metadatas:
    #     q = meta["question"].split(".")[0]
    #     if q not in sources:
    #         sources.append(q)
    #     source_text = ", ".join(sources)

    sources = []
    answer_lower = answer.lower()

    for meta in metadatas:
        q = meta["question"].split(".")[0]   # e.g., Q7
        if q.lower() in answer_lower:
            sources.append(q)

    # Fallback: if nothing matched, use top-1
    if not sources and metadatas:
        sources = [metadatas[0]["question"].split(".")[0]]

    source_text = ", ".join(sources)
    
    # Smart formatting
    # if len(sources) == 1:
    #     source_text = sources[0]
    # else:
    #     source_text = ", ".join(sources)

    return {
        "answer": answer.strip(),
        "source": source_text
    }


if __name__ == "__main__":
    print("[INFO] Loading models...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    collection = get_collection()

    query = input("Enter your question: ")

    # docs, metas = retrieve_context(query, collection, embed_model)
    # docs, metas, distances = retrieve_context(query, collection, embed_model)
    

    def is_multi_intent(query: str) -> bool:
        query_lower = query.lower()
        if " and " in query_lower or query.count("?") > 1:
            return True
        return False


    top_k = 2 if is_multi_intent(query) else 1
    docs, metas, distances = retrieve_context(query, collection, embed_model, top_k=top_k)

    result = generate_answer(query, docs, metas)

    print("\n===== FINAL ANSWER =====")
    print(result["answer"])
    print(f"\nSource: {result['source']}")