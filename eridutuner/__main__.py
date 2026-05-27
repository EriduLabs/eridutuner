import asyncio
from eridutuner.api.routes_mcp import mcp
from mcp.server.stdio import stdio_server

async def run_stdio():
    print("[EriduTuner] Starting local MCP Server via stdio transport...")
    async with stdio_server() as (read_stream, write_stream):
        await mcp.run(read_stream, write_stream, mcp.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(run_stdio())
