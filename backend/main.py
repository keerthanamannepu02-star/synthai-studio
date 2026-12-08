import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest import process_pdf, process_raw_text, process_url
from vector_store import upsert_chunks, hybrid_search_chunks, list_indexed_sources, delete_source

load_dotenv()

app = FastAPI(title="AI Research & Synthesis Workspace")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
LLM_MODEL = "gemini-3.5-flash-lite"

os.makedirs("uploads", exist_ok=True)


# --- Pydantic Schemas ---
class TextIngestRequest(BaseModel):
    title: str
    content: str


class UrlIngestRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5


class ConceptNode(BaseModel):
    id: str
    label: str
    summary: str


class ConceptEdge(BaseModel):
    source: str
    target: str
    relation: str


class ConceptMapResponse(BaseModel):
    topic: str
    nodes: List[ConceptNode]
    edges: List[ConceptEdge]


class QuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str


class QuizResponse(BaseModel):
    questions: List[QuizQuestion]


class FaithfulnessGrade(BaseModel):
    score: int
    verdict: str
    reason: str


# --- API Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "ok", "model": LLM_MODEL}


@app.get("/sources")
def get_sources():
    return {"sources": list_indexed_sources()}


@app.delete("/sources/{source_name:path}")
def remove_source(source_name: str):
    delete_source(source_name)
    return {"deleted": source_name}


@app.post("/ingest/pdf")
async def ingest_pdf_endpoint(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join("uploads", file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks = process_pdf(file_path)
    count = upsert_chunks(chunks)
    return {"source": file.filename, "chunks_indexed": count}


@app.post("/ingest/text")
def ingest_text_endpoint(req: TextIngestRequest):
    chunks = process_raw_text(req.title, req.content)
    count = upsert_chunks(chunks)
    return {"source": req.title, "chunks_indexed": count}


@app.post("/ingest/url")
def ingest_url_endpoint(req: UrlIngestRequest):
    try:
        title, chunks = process_url(req.url)
        count = upsert_chunks(chunks)
        return {"source": title, "chunks_indexed": count}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read URL: {str(e)}")


@app.post("/chat")
def chat_with_sources(req: ChatRequest):
    hits = hybrid_search_chunks(req.question, top_k=req.top_k)
    if not hits:
        return {
            "answer": "No sources indexed yet. Please upload a PDF, link, or note first!",
            "citations": [],
            "evaluation": None,
        }

    context_blocks = []
    for idx, hit in enumerate(hits, start=1):
        context_blocks.append(
            f"[{idx}] Source: {hit['source_name']} (Page {hit['page_number']})\n{hit['text']}"
        )
    context_str = "\n\n".join(context_blocks)

    # 1. Writer AI generates the grounded answer
    prompt = f"""You are a precise research assistant. Answer the user's question using ONLY the numbered sources below.
- Cite your sources inline using [1], [2], etc. whenever you state a fact from them.
- If the sources do not contain the answer, clearly state that the provided documents don't cover this.
- Be clear, structured, and concise.

SOURCES:
{context_str}

QUESTION:
{req.question}"""

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    answer_text = response.text

    # 2. Judge AI fact-checks every claim in the answer against the sources
    judge_prompt = f"""You are a strict fact-checking judge. Compare the AI ANSWER against the SOURCE PASSAGES.
Score from 0 to 100 how faithfully the answer sticks ONLY to facts present in the sources (100 = every single claim and number is directly supported; 0 = completely made up).
Give a short verdict ("Verified", "Mostly Grounded", or "Unsupported") and a 1-sentence reason.

SOURCE PASSAGES:
{context_str}

AI ANSWER:
{answer_text}"""

    judge_res = client.models.generate_content(
        model=LLM_MODEL,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FaithfulnessGrade,
            temperature=0.0,
        ),
    )

    return {
        "answer": answer_text,
        "citations": hits,
        "evaluation": judge_res.parsed,
    }


@app.post("/synthesize/concept-map")
def generate_concept_map(req: ChatRequest):
    hits = hybrid_search_chunks(req.question or "core concepts and key ideas", top_k=8)
    if not hits:
        raise HTTPException(status_code=400, detail="Upload sources first.")

    context_str = "\n\n".join([h["text"] for h in hits])

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=f"Extract the 5 to 7 most important concepts and how they connect based on these notes:\n\n{context_str}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ConceptMapResponse,
            temperature=0.2,
        ),
    )
    return response.parsed


@app.post("/synthesize/quiz")
def generate_quiz(req: ChatRequest):
    hits = hybrid_search_chunks(req.question or "key facts and concepts", top_k=8)
    if not hits:
        raise HTTPException(status_code=400, detail="Upload sources first.")

    context_str = "\n\n".join([h["text"] for h in hits])

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=f"Create 3 challenging multiple-choice questions to test understanding of these notes:\n\n{context_str}",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=QuizResponse,
            temperature=0.3,
        ),
    )
    return response.parsed