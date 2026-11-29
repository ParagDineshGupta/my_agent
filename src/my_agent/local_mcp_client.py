"""
Test client: connects to server.py with LangChain's MCP adapter,
lists the tools and calls each one (no LLM / API key needed).
"""
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.chat_models import init_chat_model
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

async def main():
    client = MultiServerMCPClient(
        {
            "weather": {
                "command": "python", # or uv
                "args": ["src/my_agent/local_mcp_server.py"], # absolute path to local_mcp_server.py
                "transport": "stdio",
            },
            "time": {
                "command": "uvx",
                "args": ["mcp-server-time"],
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

    for t in tools:
        print("---")
        # print(t.name)
        # print(t.description)
        # print(t.args)
        schema = t.args_schema
        if hasattr(schema, "model_json_schema"):
            schema = schema.model_json_schema()
        # print(schema)
        print("---")


    result = await by_name["convert_time"].ainvoke({"source_timezone": "Asia/Kolkata", "target_timezone": "America/New_York", "time": datetime.now().strftime("%H:%M")})
    print(result)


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

    from langchain.agents import create_agent

    # Initialize LLM
    llm = init_chat_model(
        model="openai:gpt-4o-mini",  # or "anthropic:claude-sonnet-4-5"
        temperature=0.7
    )

    agent = create_agent(
    llm,
    tools,
    system_prompt="You are a helpful weather assistant. Use the tools for real data.",
    )

    questions = [
        "What is the weather in Lakshdwwep right now?",
        "Is Lakshdwwep warmer than Indore today?",
        "What should I wear in Lakshdwwep?",
    ]

    # Not all tool use needs an LLM at all. If you already know which tool to call (e.g., a button in a UI that says “Get Indore weather”), you can call the MCP tool directly, like above, and skip the LLM/agent entirely. Use the agent only when you actually need the model to decide which tool fits an open-ended question.

    # for q in questions:
    #     result = await agent.ainvoke({"messages": [{"role": "user", "content": q}]})
    #     print(f"\nQ: {q}\nA: {result['messages'][-1].content}")


# asyncio.run(): the entry point that starts the event loop and runs your main coroutine.
if __name__ == "__main__":
    asyncio.run(main())