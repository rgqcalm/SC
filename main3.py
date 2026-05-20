from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

# ==========================================
# FASTAPI APP
# ==========================================

app = FastAPI(title="RAG Chatbot with FAISS")

# ==========================================
# CORS
# ==========================================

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

# ==========================================
# OLLAMA LLM
# ==========================================

llm = ChatOllama(
    model="tinyllama"
)

# ==========================================
# EMBEDDING MODEL
# ==========================================

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

# ==========================================
# VECTOR DATABASE (FAISS)
# ==========================================

# Initial dummy memory
vector_store = FAISS.from_texts(
    ["AI memory initialized"],
    embedding
)

# ==========================================
# REQUEST / RESPONSE SCHEMAS
# ==========================================

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str

# ==========================================
# MEMORY STORAGE
# ==========================================

def store_memory(user_msg: str, ai_msg: str):

    texts = [
        f"User: {user_msg}",
        f"Assistant: {ai_msg}"
    ]

    vector_store.add_texts(texts)

# ==========================================
# MEMORY RETRIEVAL (RAG)
# ==========================================

def retrieve_memory(query: str, k: int = 3):

    docs = vector_store.similarity_search(
        query,
        k=k
    )

    return "\n".join([
        doc.page_content for doc in docs
    ])

# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/")
def health():
    return {
        "status": "ok"
    }

# ==========================================
# CHAT ENDPOINT (RAG)
# ==========================================

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):

    user_msg = req.message

    # --------------------------------------
    # STEP 1: Retrieve relevant memory
    # --------------------------------------

    memory_context = retrieve_memory(user_msg)

    # --------------------------------------
    # STEP 2: Build stateful RAG prompt
    # --------------------------------------

    prompt = f"""
You are a helpful AI assistant.

Relevant memory:
{memory_context}

Current user question:
{user_msg}

Instructions:
- Use memory if relevant
- Be concise
- Do not hallucinate
"""

    print("\n========== FINAL PROMPT ==========")
    print(prompt)
    print("==================================\n")

    # --------------------------------------
    # STEP 3: Invoke LLM
    # --------------------------------------

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    ai_msg = response.content

    # --------------------------------------
    # STEP 4: Store memory
    # --------------------------------------

    store_memory(user_msg, ai_msg)

    # --------------------------------------
    # STEP 5: Return response
    # --------------------------------------

    return ChatResponse(
        reply=ai_msg
    )