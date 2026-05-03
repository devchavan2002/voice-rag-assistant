import os
import re
import json
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


def extract_faq_chunks(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    # Split based on Q1, Q2, Q3...
    pattern = r"(Q\d+\..*?)(?=Q\d+\.|$)"
    matches = re.findall(pattern, text, re.DOTALL)

    chunks = []

    for match in matches:
        question_match = re.search(r"(Q\d+\..*?\?)", match)
        question = question_match.group(1).strip() if question_match else "Unknown"

        chunks.append({
            "question": question,
            "content": match.strip()
        })

    return chunks


def store_embeddings(chunks):
    print("[INFO] Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    client = chromadb.PersistentClient(path="data/chroma_db")
    collection = client.get_or_create_collection(name="faq_collection")

    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk["content"]).tolist()

        collection.add(
            documents=[chunk["content"]],
            embeddings=[embedding],
            metadatas=[{"question": chunk["question"]}],
            ids=[str(i)]
        )

    return collection


def save_chunks(chunks, path="data/processed_chunks.json"):
    os.makedirs("data", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


if __name__ == "__main__":
    pdf_path = "input/SunriseAMC_FAQ.pdf"

    print("[INFO] Extracting FAQ chunks...")
    chunks = extract_faq_chunks(pdf_path)

    save_chunks(chunks)

    print(f"[INFO] Total chunks created: {len(chunks)}")

    collection = store_embeddings(chunks)

    print("[SUCCESS] Embeddings stored in ChromaDB")