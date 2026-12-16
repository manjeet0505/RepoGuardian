import ast
import re
from typing import Any


def chunk_python_code(
    source_code: str,
    service_name: str,
    file_path: str,
) -> list[dict[str, Any]]:
    """
    Structure-aware AST chunker for Python files.
    Captures module-level configuration/constants alongside top-level functions and classes.
    """
    if not source_code.strip():
        return []

    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return [
            {
                "text": f"# File: {file_path}\n{source_code.strip()}",
                "service_name": service_name,
                "file_path": file_path,
                "chunk_type": "code_raw",
            }
        ]

    lines = source_code.splitlines()
    chunks: list[dict[str, Any]] = []
    module_lines: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            end = getattr(node, "end_lineno", node.lineno)
            snippet = "\n".join(lines[start:end]).strip()
            if snippet:
                chunks.append(
                    {
                        "text": f"# File: {file_path} | Symbol: {node.name}\n{snippet}",
                        "service_name": service_name,
                        "file_path": file_path,
                        "chunk_type": "code",
                    }
                )
        else:
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            stmt_text = "\n".join(lines[start:end]).strip()
            if stmt_text:
                module_lines.append(stmt_text)

    if module_lines:
        module_snippet = "\n".join(module_lines).strip()
        chunks.insert(
            0,
            {
                "text": f"# File: {file_path} | Symbol: module_scope\n{module_snippet}",
                "service_name": service_name,
                "file_path": file_path,
                "chunk_type": "code",
            },
        )

    return chunks


def chunk_incident_logs(
    log_text: str,
    service_name: str,
    file_path: str,
    max_lines_per_chunk: int = 25,
) -> list[dict[str, Any]]:
    """
    Splits raw incident logs into timestamp-bounded entries so multi-line stack traces stay intact.
    """
    if not log_text.strip():
        return []

    timestamp_pattern = re.compile(r"(?=^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2})", re.MULTILINE)
    raw_entries = [entry.strip() for entry in timestamp_pattern.split(log_text.strip()) if entry.strip()]

    chunks: list[dict[str, Any]] = []
    for entry in raw_entries:
        entry_lines = entry.splitlines()
        for i in range(0, len(entry_lines), max_lines_per_chunk):
            block = "\n".join(entry_lines[i : i + max_lines_per_chunk]).strip()
            if block:
                chunks.append(
                    {
                        "text": f"# Log File: {file_path}\n{block}",
                        "service_name": service_name,
                        "file_path": file_path,
                        "chunk_type": "log",
                    }
                )

    return chunks