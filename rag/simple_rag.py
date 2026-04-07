import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

# -------------------------
# Load embedding model once
# -------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------
# Sample documents (replace later)
# -------------------------
documents = [
    "Laravel is a PHP framework used for backend development.",
    "FAISS is used for efficient vector similarity search.",
    "Ollama allows running large language models locally.",
    "PostgreSQL is an advanced open-source relational database."
]

# -------------------------
# Build FAISS index
# -------------------------
doc_embeddings = embedder.encode(documents)

dimension = doc_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# -------------------------
# Query Function
# -------------------------
def ask_simple_rag(question: str):

    query_embedding = embedder.encode([question])

    k = 2

    distances, indices = index.search(np.array(query_embedding), k)

    context_docs = [documents[i] for i in indices[0]]

    context = "\n".join(context_docs)

    prompt = f"""
Use the following context to answer.

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "answer": response["message"]["content"],
        "context": context_docs
    }