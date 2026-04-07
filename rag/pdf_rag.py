import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama
from pypdf import PdfReader

# -------------------------
# Load embedding model
# -------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
index = None


# -------------------------
# Load PDF
# -------------------------
def load_pdf(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


# -------------------------
# Split text into chunks
# -------------------------
def split_text(text, chunk_size=300):

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)

    return chunks


# -------------------------
# Build FAISS index
# -------------------------
def build_pdf_index():

    global documents, index

    text = load_pdf("data/pdf_rag.pdf")

    documents = split_text(text)

    embeddings = embedder.encode(documents)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))


# -------------------------
# Ask PDF RAG
# -------------------------
def ask_pdf_rag(question):

    global index, documents

    if index is None:
        build_pdf_index()

    query_embedding = embedder.encode([question])

    k = 3

    distances, indices = index.search(np.array(query_embedding), k)

    context_docs = [documents[i] for i in indices[0]]

    context = "\n".join(context_docs)

    prompt = f"""
Answer the question using ONLY the context below.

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