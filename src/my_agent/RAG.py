# RAG pipeline (Indexing + Query): Documents -> Load -> Chunk -> Embed (Convert each chunk into a vector.) -> Store (in a vector database) -> Retrieve(most similar chunk) -> Generate -> Answer
# Two phases
# Indexing pipeline (done once, or when documents change): Load, Chunk, Embed, Store.
# Query pipeline (done on every question): Retrieve, Generate.

from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END

from dotenv import load_dotenv
from my_agent.utils import get_llm
load_dotenv()

from my_agent.RAG_indexing_pipeline import run_indexing_pipeline

run_indexing_pipeline()

# Query pipeline

from my_agent.utils import get_vector_store
vector_store = get_vector_store()

#k: How many chunks the retriever returns.
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm=get_llm()

# ---------- 2. STATE ----------
class RAGState(BaseModel):
    question: str
    context: list[str] = []
    answer: str = ""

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

# ---------- 4. GRAPH ----------
builder = StateGraph(RAGState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

def main() -> None:
    # ---------- 5. RUN ----------
    result = graph.invoke({"question": "whose resume is this and what is his experience? and let me know who is B and P"})
    print(result["answer"])

if __name__ == "__main__":
    main()