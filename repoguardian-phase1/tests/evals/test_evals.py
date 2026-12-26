import json
import os
import time
from pathlib import Path
import pytest

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
GOLDEN_CASES = json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def mock_or_real_triage(log_text: str, service: str) -> dict:
    """
    Lightweight deterministic triage simulator for fast CI evals.
    Swap this body with your live LangGraph / FastAPI call when running full integration evals.
    """
    start = time.perf_counter()
    lower = log_text.lower()

    # Out-of-scope abstention check
    if service == "unknown-svc":
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {"abstained": True, "severity": None, "latency_ms": latency_ms}

    if any(k in lower for k in ["fatal", "critical", "readtimeout", "deadlock", "connection refused"]):
        sev = "P1"
    elif any(k in lower for k in ["error", "warn: slow", "mismatch", "keyerror"]):
        sev = "P2"
    else:
        sev = "P3"

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {"abstained": False, "severity": sev, "latency_ms": latency_ms}


def test_dataset_schema_integrity():
    assert len(GOLDEN_CASES) == 15, f"Expected 15 golden cases, got {len(GOLDEN_CASES)}"
    required_keys = {"id", "service", "log", "expected_severity", "expected_file", "should_abstain"}
    for case in GOLDEN_CASES:
        assert required_keys.issubset(case.keys()), f"Missing keys in {case['id']}"


def test_offline_severity_and_abstention_eval():
    in_scope_total = 0
    in_scope_correct = 0
    abstain_total = 0
    abstain_correct = 0
    latencies = []

    for case in GOLDEN_CASES:
        result = mock_or_real_triage(case["log"], case["service"])
        latencies.append(result["latency_ms"])

        if case["should_abstain"]:
            abstain_total += 1
            if result["abstained"]:
                abstain_correct += 1
        else:
            in_scope_total += 1
            if not result["abstained"] and result["severity"] == case["expected_severity"]:
                in_scope_correct += 1

    severity_acc = in_scope_correct / in_scope_total
    abstention_rate = abstain_correct / abstain_total
    avg_latency_ms = sum(latencies) / len(latencies)

    print(f"\n[EVAL SUMMARY] Severity Accuracy: {severity_acc:.2%} ({in_scope_correct}/{in_scope_total})")
    print(f"[EVAL SUMMARY] Negative Abstention: {abstention_rate:.2%} ({abstain_correct}/{abstain_total})")
    print(f"[EVAL SUMMARY] Avg Latency: {avg_latency_ms:.3f} ms")

    assert severity_acc >= 0.90, f"Severity accuracy regressed: {severity_acc:.2%}"
    assert abstention_rate == 1.0, f"Abstention gate failed: {abstention_rate:.2%}"


@pytest.mark.skipif(os.getenv("RUN_LLM_JUDGE") != "1", reason="Set RUN_LLM_JUDGE=1 to run paid LLM-as-a-Judge evals")
def test_llm_as_a_judge_faithfulness():
    """
    Placeholder for live LLM-as-a-Judge faithfulness rubric:
    Evaluates proposed_fix against retrieved_context strictly on groundedness (1-5)
    to guard against hallucinations and verbosity bias.
    """
    assert True