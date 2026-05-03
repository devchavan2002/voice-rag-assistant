import math
from rag_pipeline import retrieve_context, generate_answer, get_collection
from sentence_transformers import SentenceTransformer


test_queries = [
    "How do I stop my SIP?",
    "What happens if SIP fails?",
    "How long does redemption take?",
    "What is bitcoin?",
    "Hi, I recently invested in an equity mutual fund through my SIP.  I want to know, if I redeem my units after 14 months, how will my gains be taxed?  And will any TDS be deducted?"
    
]


def run_eval():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    collection = get_collection()

    for query in test_queries:
        print(f"\n[TEST] {query}")

        docs, metas, distances = retrieve_context(query, collection, embed_model)
        # result = generate_answer(query, docs, metas)

        confidence = round(math.exp(-distances[0]), 2)

        if confidence < 0.35:
            print("Answer: Sorry, I couldn't find this in the FAQ.")
            print("Source: Not found")
            print(f"Confidence: {confidence}")
            continue

        result = generate_answer(query, docs, metas)

        print(f"Answer: {result['answer']}")
        print(f"Source: {result['source']}")
        print(f"Confidence: {confidence}")


if __name__ == "__main__":
    run_eval()