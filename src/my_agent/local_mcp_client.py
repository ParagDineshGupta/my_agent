"""
Test client: connects to server.py with LangChain's MCP adapter,
lists the tools and calls each one (no LLM / API key needed).
"""
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():
    client = MultiServerMCPClient(
        {
            "weather": {
                "command": "python", # or uv
                "args": ["src/my_agent/local_mcp_server.py"], # absolute path to local_mcp_server.py
                "transport": "stdio",
            },
            # "weather2": {
            #     "url": "http://localhost:8000/mcp",  # or "https://myserver.com/mcp"
            #     "transport": "streaming-http",  # or "http" for non-streaming
            #     }
        }
    )
    tools = await client.get_tools()
    by_name = {t.name: t for t in tools}
    print("Tools:", list(by_name))

    print(await by_name["get_current_weather"].ainvoke({"city": "Indore"}))
    print("--- 1")
    # tool.ainvoke(...) is async. The “a” stands for async, and you must use await with it.
    # tool.invoke(...) is normal (sync) and blocks until done.
    print(await by_name["get_forecast"].ainvoke({"city": "Indore", "days": 3}))
    print("--- 2")
    print(await by_name["compare_cities"].ainvoke({"city_a": "Indore", "city_b": "London"}))
    print(await by_name["clothing_advice"].ainvoke({"city": "Indore"}))

    # Optional: give `tools` to a LangChain agent so an LLM picks the tool itself:
    # from langgraph.prebuilt import create_react_agent
    # agent = create_react_agent("anthropic:claude-sonnet-4-5", tools)
    # await agent.ainvoke({"messages": "Should I carry an umbrella in Indore?"})

# asyncio.run(): the entry point that starts the event loop and runs your main coroutine.
if __name__ == "__main__":
    asyncio.run(main())