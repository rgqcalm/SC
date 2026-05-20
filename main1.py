from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_community.vectorstores import FAISS

# -----------------------------
# APP INIT
# -----------------------------
app = FastAPI(title="RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# MODELS
# -----------------------------
llm = ChatOllama(model="tinyllama")

embedding = OllamaEmbeddings(model="nomic-embed-text")

# -----------------------------
# VECTOR DB (PERSISTENT MEMORY)
# -----------------------------
vector_db = Chroma(
    persist_directory="memory_db",
    embedding_function=embedding
)

# -----------------------------
# REQUEST SCHEMA
# -----------------------------
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

# -----------------------------
# MEMORY FUNCTIONS (RAG)
# -----------------------------
def store_memory(user_msg: str, ai_msg: str):
    docs = [
        Document(page_content=f"User: {user_msg}"),
        Document(page_content=f"Assistant: {ai_msg}")
    ]
    vector_db.add_documents(docs)


def get_memory(query: str, k: int = 3):
    results = vector_db.similarity_search(query, k=k)
    return "\n".join([r.page_content for r in results])

# -----------------------------
# CHAT ENDPOINT
# -----------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):

    user_msg = req.message

    # 1. Retrieve relevant memory
    memory = get_memory(user_msg)

    # 2. Build prompt with memory
    prompt = f"""
You are a helpful AI assistant.

Relevant memory:
{memory}

User question:
{user_msg}
"""

    # 3. Call LLM
    response = llm.invoke([HumanMessage(content=prompt)])
    ai_msg = response.content

    # 4. Store new interaction
    store_memory(user_msg, ai_msg)

    return ChatResponse(reply=ai_msg)