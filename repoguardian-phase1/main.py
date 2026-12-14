import os
import json
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import ValidationError

from schemas import IncidentRequest, IncidentAnalysis, IngestRequest
from rag_engine import RepoGuardianRAG
from chunker import chunk_python_code, chunk_incident_logs

load_dotenv()

rag_engine: RepoGuardianRAG | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine
    rag_engine = RepoGuardianRAG(persist_path="./qdrant_prod_db")
    yield
    if rag_engine is not None:
        rag_engine.close()


app = FastAPI(title="RepoGuardian - Phase 1 Engine", lifespan=lifespan)
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def format_retrieved_context(hits: list[dict]) -> str:
    if not hits:
        return "No matching repository code or prior incident logs found."
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(
            f"[Context {i} | {h['file_path']} | {h['chunk_type']} | rerank={h['rerank_score']}]\n{h['text']}"
        )
    return "\n\n".join(blocks)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest_context(payload: IngestRequest):
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")

    if payload.content_type == "python":
        chunks = chunk_python_code(payload.content, payload.service_name, payload.file_path)
    else:
        chunks = chunk_incident_logs(payload.content, payload.service_name, payload.file_path)

    ingested_count = await asyncio.to_thread(rag_engine.ingest_chunks, chunks)
    return {
        "status": "ingested",
        "service_name": payload.service_name,
        "chunks_indexed": ingested_count,
    }


@app.post("/analyze", response_model=IncidentAnalysis)
async def analyze_incident(payload: IncidentRequest):
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")

    retrieved_hits = await asyncio.to_thread(
        rag_engine.retrieve,
        query=payload.error_log,
        top_k=3,
        service_filter=payload.service_name,
    )
    context_block = format_retrieved_context(retrieved_hits)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Staff Site Reliability Engineer. Analyze production error logs "
                "using the retrieved repository code and historical incident context, and return "
                "a structured incident diagnosis."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Service: {payload.service_name}\n\n"
                f"Retrieved Code & Incident Context:\n{context_block}\n\n"
                f"Active Error Log:\n{payload.error_log}"
            ),
        },
    ]

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            completion = await client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=messages,
                response_format=IncidentAnalysis,
                temperature=0.1,
            )
            parsed_result = completion.choices[0].message.parsed
            if parsed_result is None:
                raise ValueError("Model refused or returned empty structured output.")
            return parsed_result

        except (ValidationError, ValueError) as err:
            if attempt == max_retries:
                raise HTTPException(status_code=422, detail=f"Validation failed after retries: {err}")
            messages.append({
                "role": "user",
                "content": f"Your previous response failed validation with error: {err}. Please fix it."
            })
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


def format_sse(event: str, data: dict | str) -> str:
    payload = json.dumps(data) if isinstance(data, dict) else data
    return f"event: {event}\ndata: {payload}\n\n"


async def incident_event_generator(
    request: Request, payload: IncidentRequest
) -> AsyncGenerator[str, None]:
    yield format_sse("status", {"step": "retrieving_context", "message": f"Running Hybrid Search + Reranker for {payload.service_name}..."})

    retrieved_hits = []
    if rag_engine is not None:
        retrieved_hits = await asyncio.to_thread(
            rag_engine.retrieve,
            query=payload.error_log,
            top_k=3,
            service_filter=payload.service_name,
        )

    yield format_sse(
        "context",
        {
            "matches": len(retrieved_hits),
            "sources": [h["file_path"] for h in retrieved_hits],
        },
    )

    if await request.is_disconnected():
        return

    yield format_sse("status", {"step": "querying_llm", "message": "Generating grounded root-cause analysis..."})

    context_block = format_retrieved_context(retrieved_hits)
    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a senior SRE. Give a concise, code-grounded root-cause and fix."},
            {
                "role": "user",
                "content": (
                    f"Service: {payload.service_name}\n\n"
                    f"Retrieved Context:\n{context_block}\n\n"
                    f"Log: {payload.error_log}"
                ),
            },
        ],
        stream=True,
        temperature=0.2,
    )

    async for chunk in stream:
        if await request.is_disconnected():
            print("Client disconnected mid-stream. Aborting LLM stream.")
            break

        delta = chunk.choices[0].delta.content
        if delta:
            yield format_sse("token", {"text": delta})

    yield format_sse("done", {"status": "completed"})


@app.post("/stream-analyze")
async def stream_analyze_incident(request: Request, payload: IncidentRequest):
    return StreamingResponse(
        incident_event_generator(request, payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )