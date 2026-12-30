from src.ingest import ingest_document, reset_collection
from src.retriever import retrieve
from src.generator import answer_question

reset_collection()

text = """
Refund Policy
Customers can request a refund within 30 days of purchase.
Refunds are processed within 5-7 business days.
Digital products are non-refundable once downloaded.

Shipping Policy
Orders are shipped within 2 business days.
Standard delivery takes 5-7 business days.
Express delivery takes 1-2 business days.
"""

n = ingest_document("sample.txt", text)
print(f"Stored {n} chunks")

question = "How long does shipping take?"
chunks = retrieve(question, top_k=3)
print(f"\nRetrieved {len(chunks)} chunks")
for c in chunks:
    print(f"  - [source={c['source']}, chunk={c['chunk_index']}]")

answer = answer_question(question, chunks)
print("\n=== ANSWER ===")
print(answer)