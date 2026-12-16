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