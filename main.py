#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stream‑mode AI‑agent demo

The script builds a simple LangGraph agent that can call a single tool
(`get_price`) and streams the output token‑by‑token to the console.
"""

import os
import sys
from dotenv import load_dotenv
from typing import Annotated, TypedDict

# LangChain / LangGraph imports
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# --------------------------------------------------------------------------- #
# 1. LLM configuration
# --------------------------------------------------------------------------- #

load_dotenv()
llm = ChatOpenAI(
    base_url="https://llm.brojs.ru/v1",
    api_key=os.getenv("BROJS_PAT_TOKEN"),
    model="openai/gpt-oss-20b",
    temperature=0.1,
)

# --------------------------------------------------------------------------- #
# 2. Tool definition
# --------------------------------------------------------------------------- #

def get_price(product: str, city: str) -> str:
    """
    Dummy tool that pretends to fetch a price.
    In a real scenario this would query an API or database.
    """
    return f"Цена {product} в городе {city}: 100₽"

# Wrap the function into a LangGraph ToolNode
tool_node = ToolNode(tools=[get_price])

# --------------------------------------------------------------------------- #
# 3. Agent graph definition
# --------------------------------------------------------------------------- #

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def call_llm(state: State) -> dict:
    """
    Calls the LLM with the current conversation history.
    Returns a new message to be appended to the state.
    """
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(State)
builder.add_node("agent", call_llm)
builder.add_node("tools", tool_node)

# Flow: start → agent → (tool or end) → back to agent
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()

# --------------------------------------------------------------------------- #
# 4. Streaming helper functions
# --------------------------------------------------------------------------- #

def format_message(message: BaseMessage) -> str:
    """
    Formats a message for printing.
    If the message contains content, return it.
    Otherwise, assume it's a tool call and format accordingly.
    """
    if hasattr(message, "content") and message.content:
        return message.content
    # Fallback: tool call representation (simplified)
    if hasattr(message, "tool_calls") and message.tool_calls:
        tc = message.tool_calls[0]
        name = tc["name"]
        args = tc.get("args", {})
        return f"{name}({args})"
    return ""

def format_chunk_message(chunk):
    """
    Handles a 'messages' chunk from the stream.
    Prints tokens immediately and inserts a separator when the
    agent step changes.
    """
    global current_step
    message, meta = chunk
    step = meta.get("langgraph_step", 0)
    if step != current_step:
        current_step = step
        print("\n --- --- --- \n")
    content = getattr(message, "content", "")
    if content:
        # Print without newline to stream tokens
        print(content, end="", flush=True)

# --------------------------------------------------------------------------- #
# 5. Main execution – streaming the conversation
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # Ensure stdout uses UTF‑8 so that Unicode characters are printed correctly.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Example user query
    user_query = "Сколько стоит молоко в Казани?"

    # Initial state with a human message
    init_state = {"messages": [HumanMessage(content=user_query)]}

    # Start streaming
    stream = graph.stream(
        init_state,
        config={"configurable": {"thread_id": "demo-thread"}},
        stream_mode=["messages", "updates"],
    )

    current_step = 1

    for chunk_type, chunk_data in stream:
        if chunk_type == "messages":
            format_chunk_message(chunk_data)
        elif chunk_type == "updates" and isinstance(chunk_data, dict):
            # When the model finishes a step, print the last message
            model_state = chunk_data.get("model")
            if model_state:
                last_msg = model_state["messages"][-1]
                formatted = format_message(last_msg)
                if formatted:
                    print(formatted)

    # Final newline for cleanliness
    print()
