# RAG pipeline (Indexing + Query): Documents -> Load -> Chunk -> Embed (Convert each chunk into a vector.) -> Store (in a vector database) -> Retrieve(most similar chunk) -> Generate -> Answer
# Two phases
# Indexing pipeline (done once, or when documents change): Load, Chunk, Embed, Store.
# Query pipeline (done on every question): Retrieve, Generate.

from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from typing import Literal
from langgraph.types import interrupt, Command
from dotenv import load_dotenv
from my_agent.utils import get_llm
load_dotenv()
from langgraph.checkpoint.memory import InMemorySaver
import uuid

config = {"configurable": {"thread_id": str(uuid.uuid4())}}

from my_agent.RAG_indexing_pipeline import run_indexing_pipeline

run_indexing_pipeline()

# Query pipeline

from my_agent.utils import get_vector_store
vector_store = get_vector_store()

#k: How many chunks the retriever returns.
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm=get_llm()

def ask_human(payload: dict) -> dict:
    print(f"\n{payload['message']}: {payload['value']}")

    action = ""
    while action not in ("approve", "edit", "reject"):
        action = input("approve / edit / reject: ").strip().lower()

    decision = {"action": action}
    if action == "edit":
        decision["value"] = [input("New value: ")] # update the value to a list of strings, since context is a list of strings
    return decision


# ---------- 2. STATE ----------
# use dot access (state.context) instead of brackets (state["context"]).
class RAGState(BaseModel):
    question: str
    context: list[str] = []
    answer: str = ""
    approved: bool = True  # default to generate (True), can be changed to "end" if user rejects the context

# ---------- 3. NODES ----------
def retrieve(state: RAGState):
    docs = retriever.invoke(state.question)           # find similar chunks
    return {"context": [d.page_content for d in docs]}

def generate(state: RAGState):
    context_text = "\n\n".join(state.context)
    prompt = (
        "Answer using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {state.question}"
    )
    response = llm.invoke(prompt)
    return {"answer": response.content}

# ---- Generic HITL helpers ----
def review_node(state_field_name: str, message_for_user: str):
    """Creates a node that asks a person to review state[field]."""
    def review(state: RAGState):
        decision = interrupt({"message": message_for_user, "value": getattr(state, state_field_name)})
        # decision is a dict with keys "action" and "value". action is one of "approve", "edit", or "reject". value is the new value if action is "edit". this is returned by the ask_human function. we have creted this shema of the decision in the ask_human function. we can use this decision to update the state.
        print(f"User decision: {decision}")
        if decision["action"] == "approve":
            return {"approved": True}
        if decision["action"] == "edit":
            return {"approved": True, state_field_name: decision["value"]}
        return {"approved": False}

    return review


# ---------- 4. GRAPH ----------
builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("review_context", review_node("context", "Review the context"))
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "review_context")
def decider(state:RAGState) -> Literal['generate', 'end']:
    return "generate" if state.approved == True else "end"

builder.add_conditional_edges("review_context", decider, {
    "generate": "generate",
    "end": END
})
# builder.add_edge("review_context", "generate")

builder.add_edge("generate", END)

graph = builder.compile(checkpointer=InMemorySaver())

def main() -> None:
    # ---------- 5. RUN ----------
    # result = graph.invoke({"question": "whose resume is this and what is his experience? and let me know who is B and P"})
    # The same thread_id must be used to resume

    result = graph.invoke({"question": input("Enter your question: ")}, config=config)
    while "__interrupt__" in result:
        replies = {i.id: ask_human(i.value) for i in result["__interrupt__"]}
        # Cannot use Command(resume=...) without checkpointer: graph = builder.compile(checkpointer=InMemorySaver())
        result = graph.invoke(Command(resume=replies), config)
    print(result["answer"] if result["approved"] else "Rejected by reviewer.")

if __name__ == "__main__":
    main()