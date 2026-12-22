import operator
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from rag_engine import RepoGuardianRAG

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
rag = RepoGuardianRAG(persist_path="./qdrant_prod_db")


# 1. Shared State Schema
class RepoGuardianState(TypedDict):
    service_name: str
    error_log: str
    severity: str
    retrieved_chunks: list[dict]
    proposed_fix: str
    trace: Annotated[list[str], operator.add]


# 2. Node 1: Log Triager
def log_triager(state: RepoGuardianState) -> dict:
    log_lower = state["error_log"].lower()
    if any(k in log_lower for k in ["outage", "pool", "timeout", "crash", "fatal"]):
        severity = "P1"
    elif any(k in log_lower for k in ["error", "exception", "failed", "expired"]):
        severity = "P2"
    else:
        severity = "P3"

    return {
        "severity": severity,
        "trace": [f"log_triager -> severity={severity}"],
    }


# 3. Node 2: Codebase Retriever (Uses your real Hybrid RRF + Cross-Encoder)
def codebase_retriever(state: RepoGuardianState) -> dict:
    hits = rag.retrieve(
        query=state["error_log"],
        top_k=3,
        service_filter=state["service_name"],
        min_rerank_score=-3.0,
    )
    return {
        "retrieved_chunks": hits,
        "trace": [f"codebase_retriever -> found {len(hits)} grounded chunks"],
    }


# 4. Conditional Router (The "Traffic Cop")
def route_after_retrieval(
    state: RepoGuardianState,
) -> Literal["fix_proposer", "no_context_fallback"]:
    if len(state["retrieved_chunks"]) > 0:
        return "fix_proposer"
    return "no_context_fallback"


# 5. Node 3A: Fix Proposer (Only runs when grounded context exists)
def fix_proposer(state: RepoGuardianState) -> dict:
    context_text = "\n\n".join(
        f"[{h['file_path']} | score={h['rerank_score']}]\n{h['text']}"
        for h in state["retrieved_chunks"]
    )
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Staff SRE. Propose a concise, concrete fix grounded strictly "
                    "in the retrieved repository code. Cite the exact file path."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Service: {state['service_name']} | Severity: {state['severity']}\n"
                    f"Error Log:\n{state['error_log']}\n\n"
                    f"Retrieved Code Context:\n{context_text}"
                ),
            },
        ],
    )
    fix = resp.choices[0].message.content or ""
    return {
        "proposed_fix": fix,
        "trace": ["fix_proposer -> generated code-grounded fix"],
    }


# 6. Node 3B: Safe Abstention Fallback (Prevents hallucination)
def no_context_fallback(state: RepoGuardianState) -> dict:
    return {
        "proposed_fix": (
            f"Abstained: No matching code or historical logs found in '{state['service_name']}' "
            "above the reranker confidence threshold (-3.0). Manual investigation required."
        ),
        "trace": ["no_context_fallback -> abstained safely"],
    }


# 7. Build & Compile the Graph
builder = StateGraph(RepoGuardianState)

builder.add_node("log_triager", log_triager)
builder.add_node("codebase_retriever", codebase_retriever)
builder.add_node("fix_proposer", fix_proposer)
builder.add_node("no_context_fallback", no_context_fallback)

builder.add_edge(START, "log_triager")
builder.add_edge("log_triager", "codebase_retriever")
builder.add_conditional_edges(
    "codebase_retriever",
    route_after_retrieval,
    {
        "fix_proposer": "fix_proposer",
        "no_context_fallback": "no_context_fallback",
    },
)
builder.add_edge("fix_proposer", END)
builder.add_edge("no_context_fallback", END)

graph = builder.compile()


if __name__ == "__main__":
    test_cases = [
        {
            "label": "Test 1: Out-of-scope error (Should ABSTAIN)",
            "service_name": "billing-api",
            "error_log": "Kubernetes CrashLoopBackOff on firebase-push-notifier pod",
        },
        {
            "label": "Test 2: Real pool timeout (Should FIX if indexed in qdrant_prod_db)",
            "service_name": "billing-api",
            "error_log": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
        },
    ]

    for case in test_cases:
        print(f"\n=== {case['label']} ===")
        result = graph.invoke({
            "service_name": case["service_name"],
            "error_log": case["error_log"],
            "severity": "UNKNOWN",
            "retrieved_chunks": [],
            "proposed_fix": "",
            "trace": ["graph started"],
        })
        print("Trace:")
        for step in result["trace"]:
            print("  -", step)
        print("Output:\n", result["proposed_fix"])

    rag.close()