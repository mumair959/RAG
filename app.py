from fastapi import FastAPI
from models.request_models import QuestionRequest

from rag.simple_rag import ask_simple_rag
from rag.mysql_rag import ask_mysql_rag
from rag.pdf_rag import ask_pdf_rag

app = FastAPI(title="RAG REST APIs")

# -------------------------
# Health Check Endpoint
# -------------------------
@app.post("/rag/test")
def ask_question():
    return {"message": "RAG endpoints are working!"}

# -------------------------
# Simple RAG Endpoint
# -------------------------
@app.post("/rag/simple")
def simple_rag_endpoint(request: QuestionRequest):

    result = ask_simple_rag(request.question)

    return result


# -------------------------
# MySQL RAG Endpoint
# -------------------------
@app.post("/rag/mysql")
def mysql_rag_endpoint(request: QuestionRequest):

    result = ask_mysql_rag(request.question)

    return result

# -------------------------
# PDF RAG Endpoint
# -------------------------
@app.post("/rag/pdf")
def pdf_rag_endpoint(request: QuestionRequest):

    result = ask_pdf_rag(request.question)

    return result