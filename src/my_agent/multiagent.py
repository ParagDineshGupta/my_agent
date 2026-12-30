# isolated file
import os

from dotenv import load_dotenv

load_dotenv()
from langchain.tools import tool
from pprint import pprint

@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x ** 2

from langchain.agents import create_agent

# create subagents
MODEL_NAME = os.getenv("AGENT_MODEL", "openai:gpt-4o-mini")
subagent_1 = create_agent(
    model=MODEL_NAME,
    tools=[square_root]
)

subagent_2 = create_agent(
    model=MODEL_NAME,
    tools=[square]
)

from langchain.messages import HumanMessage

@tool
def call_subagent_1(x: float) -> float:
    """Call subagent 1 in order to calculate the square root of a number"""
    response = subagent_1.invoke({"messages": [HumanMessage(content=f"Calculate the square root of {x}")]})
    return response["messages"][-1].content

@tool
def call_subagent_2(x: float) -> float:
    """Call subagent 2 in order to calculate the square of a number"""
    response = subagent_2.invoke({"messages": [HumanMessage(content=f"Calculate the square of {x}")]})
    return response["messages"][-1].content

## Creating the main agent

main_agent = create_agent(
    model=MODEL_NAME,
    tools=[call_subagent_1, call_subagent_2],
    system_prompt="You are a helpful assistant who can call subagents to calculate the square root or square of a number.")


def main() -> None:
    question = "What is the square root of 456?"
    response = main_agent.invoke({"messages": [HumanMessage(content=question)]})
    pprint(response)


if __name__ == "__main__":
    main()
