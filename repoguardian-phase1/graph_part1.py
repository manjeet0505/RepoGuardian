import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


# 1. Define the shared State schema
class IncidentState(TypedDict):
    service_name: str
    error_log: str
    severity: str                                  # Overwrites on each update
    trace: Annotated[list[str], operator.add]      # Appends on each update (Reducer)


# 2. Node 1: Log Triager
def log_triager(state: IncidentState) -> dict:
    log_lower = state["error_log"].lower()
    if "pool" in log_lower or "timeout" in log_lower or "down" in log_lower:
        sev = "P1"
    else:
        sev = "P2"

    return {
        "severity": sev,
        "trace": [f"log_triager ran -> set severity={sev}"],
    }


# 3. Node 2: Summary Formatter
def summary_node(state: IncidentState) -> dict:
    return {
        "trace": [
            f"summary_node ran -> service={state['service_name']}, severity={state['severity']}"
        ],
    }


# 4. Build the Graph
builder = StateGraph(IncidentState)

builder.add_node("log_triager", log_triager)
builder.add_node("summary_node", summary_node)

builder.add_edge(START, "log_triager")
builder.add_edge("log_triager", "summary_node")
builder.add_edge("summary_node", END)

graph = builder.compile()


if __name__ == "__main__":
    initial_state: IncidentState = {
        "service_name": "billing-api",
        "error_log": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
        "severity": "UNKNOWN",
        "trace": ["graph started"],
    }

    final_state = graph.invoke(initial_state)

    print("=== Final State ===")
    print("service_name :", final_state["service_name"])
    print("severity     :", final_state["severity"], "(overwrote 'UNKNOWN')")
    print("trace        :")
    for step in final_state["trace"]:
        print("  -", step)