import logging
import os
from typing import Optional

from celery import Celery
from dotenv import load_dotenv
from openai import OpenAI

from rag_engine import RepoGuardianRAG
from schemas import IncidentAnalysis

load_dotenv()

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_prod_db")

celery_app = Celery(
    "repoguardian",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)

# Lazy singletons initialized once per worker process
_rag_engine: Optional[RepoGuardianRAG] = None
_openai_client: Optional[OpenAI] = None


def get_worker_rag() -> RepoGuardianRAG:
    global _rag_engine
    if _rag_engine is None:
        logger.info("Initializing RepoGuardianRAG in Celery worker at %s", QDRANT_PATH)
        _rag_engine = RepoGuardianRAG(persist_path=QDRANT_PATH)
    return _rag_engine


def get_worker_openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _openai_client


def format_retrieved_context(hits: list[dict]) -> str:
    if not hits:
        return "No matching repository code or prior incident logs found."
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(
            f"[Context {i} | {h['file_path']} | {h['chunk_type']} | rerank={h['rerank_score']}]\n{h['text']}"
        )
    return "\n\n".join(blocks)


@celery_app.task(
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,      # 2s, 4s, 8s exponential backoff
    retry_kwargs={"max_retries": 3},
)
def triage_incident_task(
    self,
    incident_log: str,
    service_name: str = "default",
) -> dict:
    """Background RAG + LLM structured incident triage task."""
    logger.info(
        "Starting async RAG triage: task_id=%s service=%s",
        self.request.id,
        service_name,
    )

    rag = get_worker_rag()
    client = get_worker_openai()

    # 1. Retrieve grounded code + historical incident context from Qdrant
    retrieved_hits = rag.retrieve(
        query=incident_log,
        top_k=3,
        service_filter=service_name if service_name != "default" else None,
    )
    context_block = format_retrieved_context(retrieved_hits)

    # 2. Run structured SRE diagnosis with OpenAI
    completion = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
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
                    f"Service: {service_name}\n\n"
                    f"Retrieved Code & Incident Context:\n{context_block}\n\n"
                    f"Active Error Log:\n{incident_log}"
                ),
            },
        ],
        response_format=IncidentAnalysis,
        temperature=0.1,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned empty structured output.")

    return {
        "task_id": self.request.id,
        "status": "completed",
        "service_name": service_name,
        "input_preview": incident_log[:120],
        "sources": [h["file_path"] for h in retrieved_hits],
        "analysis": parsed.model_dump(),
    }