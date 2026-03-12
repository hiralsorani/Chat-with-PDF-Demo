"""
Chat with your PDF - Backend API
Stack: LangChain + ChromaDB + HuggingFace Embeddings + Ollama LLM
100% FREE - No paid API keys required!
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
app = FastAPI(title="Chat with PDF", description="100% Free PDF Chat using LangChain + ChromaDB + HuggingFace + Ollama")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ────────────────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploads")
CHROMA_DIR = Path("chroma_db")
UPLOAD_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)

# FREE HuggingFace embedding model (runs locally, no API key needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Ollama model - must be pulled first: `ollama pull llama3.2`
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── Global state ──────────────────────────────────────────────────────────────
qa_chains: dict = {}          # session_id -> chain
uploaded_pdfs: list = []      # track uploaded PDF names

# ── Models ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: str

class UploadResponse(BaseModel):
    message: str
    session_id: str
    filename: str
    pages: int

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_embeddings():
    """Load HuggingFace embeddings (FREE, runs locally)"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

def get_llm():
    """Load Ollama LLM (FREE, runs locally)"""
    return Ollama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
        num_ctx=4096,
    )

CUSTOM_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""You are a helpful assistant that answers questions based on the provided PDF document.
Use ONLY the context below to answer. If unsure, say "I don't have enough information in the document to answer that."

Chat History:
{chat_history}

Context from PDF:
{context}

Question: {question}

Answer:"""
)

def build_qa_chain(vectorstore: Chroma) -> ConversationalRetrievalChain:
    """Build a conversational RAG chain"""
    llm = get_llm()
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 10}
    )
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": CUSTOM_PROMPT},
        verbose=False
    )
    return chain

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = Path("index.html")
    if html_path.exists():
        with open(html_path, encoding="utf-8", errors="replace") as f:
            return f.read()
    return HTMLResponse("<h1>PDF Chat API is running. Open index.html in a browser.</h1>")

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a PDF file"""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Save PDF
    pdf_path = UPLOAD_DIR / file.filename
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # Load & split PDF
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()
        page_count = len(documents)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        chunks = splitter.split_documents(documents)

        # Create session ID from filename
        session_id = file.filename.replace(".pdf", "").replace(" ", "_")

        # Build ChromaDB vector store (persisted locally)
        persist_dir = str(CHROMA_DIR / session_id)
        embeddings = get_embeddings()
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name=session_id
        )
        vectorstore.persist()

        # Build QA chain and cache it
        qa_chains[session_id] = build_qa_chain(vectorstore)
        uploaded_pdfs.append({"name": file.filename, "session_id": session_id, "pages": page_count})

        return UploadResponse(
            message=f"Successfully processed {page_count} pages and {len(chunks)} chunks",
            session_id=session_id,
            filename=file.filename,
            pages=page_count
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with uploaded PDF"""
    session_id = request.session_id

    # Load chain from cache or rebuild from persisted ChromaDB
    if session_id not in qa_chains:
        persist_dir = str(CHROMA_DIR / session_id)
        if not Path(persist_dir).exists():
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found. Please upload a PDF first.")
        embeddings = get_embeddings()
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name=session_id
        )
        qa_chains[session_id] = build_qa_chain(vectorstore)

    try:
        chain = qa_chains[session_id]
        result = chain({"question": request.question})
        answer = result.get("answer", "I couldn't generate an answer.")
        sources = list(set([
            f"Page {doc.metadata.get('page', '?') + 1}"
            for doc in result.get("source_documents", [])
        ]))
        return ChatResponse(answer=answer, sources=sorted(sources), session_id=session_id)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


@app.get("/sessions")
async def list_sessions():
    """List all uploaded PDFs"""
    return {"pdfs": uploaded_pdfs}


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and its vector store"""
    if session_id in qa_chains:
        del qa_chains[session_id]
    persist_dir = CHROMA_DIR / session_id
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    return {"message": f"Session '{session_id}' deleted"}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "ollama_model": OLLAMA_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "active_sessions": len(qa_chains)
    }


if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Chat with PDF Server Starting...")
    print(f"📦 Embedding Model : {EMBEDDING_MODEL} (FREE, local)")
    print(f"🤖 LLM             : {OLLAMA_MODEL} via Ollama (FREE, local)")
    print(f"🗄️  Vector Store    : ChromaDB (FREE, local)")
    print(f"🌐 Open            : http://localhost:8000\n")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
