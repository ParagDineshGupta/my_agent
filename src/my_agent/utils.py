
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

def get_vector_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vector_store = Chroma(
        collection_name="my_docs",
        embedding_function=embeddings,
        persist_directory="./chroma_db",   # data saved here
    )
    return vector_store

def get_llm():
    return init_chat_model(
        model="openai:gpt-4o-mini",  # or "anthropic:claude-sonnet-4-5"
        temperature=0.7
    )

def chat(graph: StateGraph, get_state: callable = None, get_response: callable = None):
    config = {"configurable":{"thread_id":"my-bot-1"}}

    while True:
        query = input("User: ")
        if query.lower() in ["quit", "exit", "bye"]:
            print("Thanks for using me !")
            break

        print("You:", query)
        graph_state = {"messages":[{"role":"user", "content": query}]} if get_state is None else get_state(query)

        # invoke: Runs the graph once and returns the final state, All state fields are returned
        res = graph.invoke(
            graph_state,
            config
            )

        # ans = res["messages"][-1].content
        print("AI: ", res)
        if get_response:
            get_response(res)