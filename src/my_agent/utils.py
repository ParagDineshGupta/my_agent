
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph
from dotenv import load_dotenv
load_dotenv()

def get_llm():
    return init_chat_model(
        model="openai:gpt-4o-mini",  # or "anthropic:claude-sonnet-4-5"
        temperature=0.7
    )

def chat(graph: StateGraph):
    config = {"configurable":{"thread_id":"my-bot-1"}}
    while True:
        query = input("User: ")
        if query.lower() in ["quit", "exit", "bye"]:
            print("Thanks for using me !")
            break

        print("You:", query)

        res = graph.invoke(
            {"messages":[{"role":"user", "content":query}]},
            config
            )

        ans = res["messages"][-1].content
        print("AI: ", ans)