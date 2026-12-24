import os
import subprocess
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

# 1. Initialize FastMCP Server
mcp = MCPServer("RepoGuardian-Diagnostics")

# Sandbox root: agent can only inspect files inside this directory
REPO_ROOT = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".py", ".md", ".txt", ".yml", ".yaml"}
IGNORED_DIRS = {"venv", ".venv", ".git", "__pycache__", "qdrant_prod_db"}


def _is_safe_path(path: Path) -> bool:
    """Prevent path traversal outside REPO_ROOT and block secrets like .env."""
    try:
        resolved = path.resolve()
        if REPO_ROOT not in resolved.parents and resolved != REPO_ROOT:
            return False
        if resolved.name.startswith(".env"):
            return False
        return True
    except Exception:
        return False


# Tool 1: Safe Repository File Search (Read-Only)
@mcp.tool()
def search_repo_files(keyword: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search repository source files for a keyword (read-only, sandboxed)."""
    if not keyword or len(keyword.strip()) < 2:
        return [{"error": "Keyword must be at least 2 characters long."}]

    needle = keyword.lower().strip()
    cap = max(1, min(max_results, 20))
    matches: list[dict[str, Any]] = []

    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for filename in files:
            file_path = Path(root) / filename
            if file_path.suffix not in ALLOWED_EXTENSIONS or not _is_safe_path(file_path):
                continue

            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if needle in line.lower():
                        matches.append({
                            "file_path": str(file_path.relative_to(REPO_ROOT)),
                            "line_number": line_no,
                            "snippet": line.strip()[:160],
                        })
                        if len(matches) >= cap:
                            return matches
            except Exception:
                continue

    return matches or [{"message": f"No matches found for '{keyword}'."}]


# Tool 2: Recent Git Commits (Read-Only, shell=False prevents command injection)
@mcp.tool()
def get_recent_commits(limit: int = 5) -> list[dict[str, str]]:
    """Fetch recent git commits from the repository to spot regression changes."""
    safe_limit = max(1, min(limit, 20))
    try:
        result = subprocess.run(
            ["git", "log", f"-n{safe_limit}", "--pretty=format:%h|%an|%ad|%s", "--date=short"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            shell=False,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            return [{"error": result.stderr.strip() or "Git log failed."}]

        commits = []
        for row in result.stdout.strip().splitlines():
            parts = row.split("|", 3)
            if len(parts) == 4:
                commits.append({
                    "hash": parts[0],
                    "author": parts[1],
                    "date": parts[2],
                    "message": parts[3],
                })
        return commits
    except Exception as exc:
        return [{"error": str(exc)}]


# Tool 3: Service Metrics (Read-Only Telemetry)
@mcp.tool()
def fetch_service_metrics(service_name: str) -> dict[str, Any]:
    """Fetch current health and latency metrics for a given microservice."""
    mock_telemetry = {
        "billing-api": {
            "status": "degraded",
            "error_rate_pct": 14.2,
            "p95_latency_ms": 2840,
            "db_pool_active": 15,
            "db_pool_max": 15,
        },
        "auth-service": {
            "status": "healthy",
            "error_rate_pct": 0.1,
            "p95_latency_ms": 110,
            "db_pool_active": 3,
            "db_pool_max": 15,
        },
    }
    key = service_name.strip().lower()
    if key not in mock_telemetry:
        return {"error": f"Unknown service '{service_name}'. Available: {list(mock_telemetry.keys())}"}
    return {"service": key, **mock_telemetry[key]}


if __name__ == "__main__":
    # Runs over standard stdio transport (used by Claude Desktop, Windsurf, MCP Clients)
    mcp.run(transport="stdio")