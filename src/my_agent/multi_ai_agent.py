# %%
from dotenv import load_dotenv
load_dotenv()

# %%
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing import Literal

## Libs for Agents
from langchain.agents import create_agent
from langchain.tools import tool
from my_agent.utils import get_llm, chat


# %%
## coding, google_search, weather

class FlowState(BaseModel):
    question:str = Field(description="User Asked Question")
    category : Literal['coding', 'google_search', 'weather'] = Field(default="google_search")
    answer : str = Field(default="")

# %%
class QuestionCategory(BaseModel):
    category : Literal['coding', 'google_search', 'weather'] = Field(default="google_search",
                                                                     description="Question Category")

# %%
### Define Your Agents - googleSearchAgent, Weather Agent

from my_agent.google_search import google_search
google_agent = create_agent(
    model=get_llm(),
    tools=[google_search],
    system_prompt="You are a agent and can search for any question on google."
)


## Weather Agent
@tool
def get_weather(city:str):
    """It provide real time weather details for any city"""
    return f"The current temperature in {city} is 23.C"

weather_agent = create_agent(
    model=get_llm(),
    tools=[get_weather],
    system_prompt="You are a agent and can provide real time weather details."
)

# %%
def check_question_category(state:FlowState) -> FlowState:
    llm = get_llm()
    st_llm = llm.with_structured_output(QuestionCategory)
    res = st_llm.invoke(f"I want to know the category of my question, question is : {state.question}. these are the categories available: 'coding', 'google_search', 'weather'. If you are not sure then just give 'google_search' as a category")
    print(f"Question Category : {res.category}")
    state.category = res.category
    return state

# %%
# Routing function, conditional edge: A function that reads the state and returns the next node name or a list of names to run several nodes at once.
def route(state:FlowState) -> Literal['coding', 'google_search', 'weather']:
    return state.category


# %%
def coding_node(state:FlowState) -> FlowState:
    print("Coding NODE...")
    res = llm.invoke(f"You are a coding expert: {state.question}")
    state.answer = res.content
    return state


def weather_node(state:FlowState) -> FlowState:
    res = weather_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state


def google_search_node(state:FlowState) -> FlowState:
    res = google_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state

# %%
graph = StateGraph(FlowState)

graph.add_node("check_question_category", check_question_category)
graph.add_node("coding", coding_node)
graph.add_node("weather", weather_node)
graph.add_node("google_search", google_search_node)

graph.add_edge(START, "check_question_category")
# Conditional edge: An edge whose destination depends on the state what it returns.
graph.add_conditional_edges("check_question_category", route, {
    "coding": "coding",
    "weather": "weather",
    "google_search": "google_search"
    # "other": "END"
}) # 3rd optional param is used for mapping the state to the next node name.
graph.add_edge("coding", END)
graph.add_edge("weather", END)
graph.add_edge("google_search", END)

graph = graph.compile()

# %%
from IPython.display import Image
Image(graph.get_graph().draw_mermaid_png())

# %%
chat(graph, get_state=lambda q: {"question": q})


