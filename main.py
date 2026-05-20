from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

app = FastAPI(title="Vue-FastAPI-LangChain-Ollama Chatbot")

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


# Ollama model
llm = ChatOllama(model="tinyllama")

# Simple in-memory chat history
chat_history = []

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    user_msg = req.message

    # Add user message Store user message into memory
    chat_history.append(HumanMessage(content=user_msg))

    # Call LLM via LangChain
    response = llm.invoke(chat_history)

    # Store AI response  Adds AI reply back into memory. This way, the conversation history is maintained across turns, allowing the model to generate contextually relevant responses based on the entire dialogue.
   
    chat_history.append(AIMessage(content=response.content))

    return ChatResponse(reply=response.content)