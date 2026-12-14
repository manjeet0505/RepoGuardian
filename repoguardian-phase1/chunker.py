import ast
import re
from typing import Any


def chunk_python_code(
    source_code: str, service_name: str, file_path: str
) -> list[dict[str, Any]]:
    """Split Python source code along top-level function and class boundaries via AST."""
    chunks: list[dict[str, Any]] = []
    lines = source_code.splitlines()

    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return [
            {
                "text": source_code.strip(),
                "service_name": service_name,
                "file_path": file_path,
                "chunk_type": "code",
            }
        ]

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", len(lines))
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

    if not chunks and source_code.strip():
        chunks.append(
            {
                "text": f"# File: {file_path}\n{source_code.strip()}",
                "service_name": service_name,
                "file_path": file_path,
                "chunk_type": "code",
            }
        )

    return chunks


def chunk_incident_logs(
    raw_logs: str, service_name: str, file_path: str = "runtime.log"
) -> list[dict[str, Any]]:
    """Split raw log streams on ISO timestamps or Traceback headers so stack traces stay intact."""
    pattern = r"(?=\n(?:\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}|Traceback \(most recent call last\):))"
    entries = re.split(pattern, raw_logs.strip())

    chunks: list[dict[str, Any]] = []
    for entry in entries:
        cleaned = entry.strip()
        if cleaned:
            chunks.append(
                {
                    "text": cleaned,
                    "service_name": service_name,
                    "file_path": file_path,
                    "chunk_type": "incident_log",
                }
            )
    return chunks