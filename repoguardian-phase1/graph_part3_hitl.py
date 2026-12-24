import operator
import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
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


# 2. Nodes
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


def route_after_retrieval(
    state: RepoGuardianState,
) -> Literal["fix_proposer", "no_context_fallback"]:
    if len(state["retrieved_chunks"]) > 0:
        return "fix_proposer"
    return "no_context_fallback"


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
    return {
        "proposed_fix": resp.choices[0].message.content or "",
        "trace": ["fix_proposer -> generated code-grounded fix"],
    }


def no_context_fallback(state: RepoGuardianState) -> dict:
    return {
        "proposed_fix": (
            f"Abstained: No matching code found in '{state['service_name']}' above threshold (-3.0)."
        ),
        "trace": ["no_context_fallback -> abstained safely"],
    }


# 3. Build Graph WITH Checkpointer + HITL Interrupt Gate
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

checkpointer = MemorySaver()
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["fix_proposer"],
)


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "incident-101"}}

    print("=== PHASE 1: Run until HITL Approval Gate ===")
    graph.invoke(
        {
            "service_name": "billing-api",
            "error_log": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
            "severity": "UNKNOWN",
            "retrieved_chunks": [],
            "proposed_fix": "",
            "trace": ["graph started"],
        },
        config=config,
    )

    snapshot = graph.get_state(config)
    print("Paused before node(s):", snapshot.next)
    print("Severity so far      :", snapshot.values["severity"])
    print("Retrieved files      :", [c["file_path"] for c in snapshot.values["retrieved_chunks"]])
    print("Trace so far         :", snapshot.values["trace"])

    approval = input("\nApprove running fix_proposer? (y/n): ").strip().lower()
    if approval == "y":
        print("\n=== PHASE 2: Resuming from Checkpoint ===")
        final_state = graph.invoke(None, config=config)
        print("Trace:\n - " + "\n - ".join(final_state["trace"]))
        print("\nProposed Fix:\n", final_state["proposed_fix"])
    else:
        print("\nAborted by human reviewer. fix_proposer was NOT executed.")

    rag.close()