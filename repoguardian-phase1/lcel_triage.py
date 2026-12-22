import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))


# ---------------------------------------------------------------------------
# 1. Define Tools (This is what llm.bind_tools serializes into JSON schemas)
# ---------------------------------------------------------------------------
@tool
def search_repo_files(service_name: str, query: str) -> str:
    """Search indexed source code and incident logs for a specific microservice."""
    return f"[MOCK] Found matching code in {service_name} for query: {query}"


@tool
def get_recent_commits(service_name: str, limit: int = 3) -> str:
    """Fetch recent git commits for a microservice to check for regressions."""
    return f"[MOCK] Last {limit} commits on {service_name}: fix(db) pool_timeout tweak"


# ---------------------------------------------------------------------------
# 2. Branch A: RunnableSequence (prompt | llm | StrOutputParser)
# ---------------------------------------------------------------------------
severity_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify this error log as strictly one of: P1, P2, or P3. Return only the label."),
    ("user", "Service: {service_name}\nLog: {error_log}"),
])
severity_chain = severity_prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# 3. Branch B: Pure Python step wrapped as a RunnableLambda (like RAG lookup)
# ---------------------------------------------------------------------------
def quick_hint_lookup(inputs: dict) -> str:
    log_lower = inputs["error_log"].lower()
    if "pool" in log_lower or "timeout" in log_lower:
        return "Check app/db/session.py (pool_size / pool_timeout / db.close())"
    if "jwt" in log_lower or "token" in log_lower:
        return "Check app/security/jwt_manager.py (ExpiredSignatureError)"
    return "Run full Qdrant hybrid retrieval"


runbook_chain = RunnableLambda(quick_hint_lookup)


# ---------------------------------------------------------------------------
# 4. RunnableParallel: Runs Branch A + Branch B concurrently in one step
# ---------------------------------------------------------------------------
parallel_triage = RunnableParallel(
    severity=severity_chain,
    runbook_hint=runbook_chain,
)


# ---------------------------------------------------------------------------
# 5. bind_tools: Inspect raw AIMessage.tool_calls (LLM decides, doesn't execute)
# ---------------------------------------------------------------------------
llm_with_tools = llm.bind_tools([search_repo_files, get_recent_commits])


def main() -> None:
    sample_incident = {
        "service_name": "billing-api",
        "error_log": "sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached",
    }

    print("=== 1. RunnableParallel Output (Severity + Hint ran together) ===")
    triage_result = parallel_triage.invoke(sample_incident)
    print(triage_result)

    print("\n=== 2. bind_tools Output (Raw AIMessage.tool_calls) ===")
    ai_msg = llm_with_tools.invoke(
        f"Investigate this {sample_incident['service_name']} outage by calling the right tools: "
        f"{sample_incident['error_log']}"
    )
    print("Text content:", repr(ai_msg.content))
    print("Tool calls requested by LLM:")
    for call in ai_msg.tool_calls:
        print(" ->", call)


if __name__ == "__main__":
    main()
    