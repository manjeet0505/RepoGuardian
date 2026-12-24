import asyncio
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    # Spawn your MCP server using the same venv Python executable
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["repoguardian_mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # 1. MCP Handshake
            await session.initialize()
            print("=== 1. MCP Handshake Complete ===")

            # 2. Discover Exposed Tools
            tools_response = await session.list_tools()
            print("\n=== 2. Discovered Tools ===")
            for tool in tools_response.tools:
                print(f"  - {tool.name}: {tool.description}")

            # 3. Call Tool 1: search_repo_files
            print("\n=== 3. Tool Call: search_repo_files('interrupt_before') ===")
            search_res = await session.call_tool(
                "search_repo_files",
                arguments={"keyword": "interrupt_before", "max_results": 3},
            )
            print(search_res.content[0].text)

            # 4. Call Tool 2: get_recent_commits
            print("\n=== 4. Tool Call: get_recent_commits(3) ===")
            commits_res = await session.call_tool(
                "get_recent_commits",
                arguments={"limit": 3},
            )
            print(commits_res.content[0].text)

            # 5. Call Tool 3: fetch_service_metrics
            print("\n=== 5. Tool Call: fetch_service_metrics('billing-api') ===")
            metrics_res = await session.call_tool(
                "fetch_service_metrics",
                arguments={"service_name": "billing-api"},
            )
            print(metrics_res.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())