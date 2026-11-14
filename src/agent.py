"""
LangGraph agent: decides which tools to call to evaluate a job posting.

Graph:
  START -> analyze_job -> retrieve_cv -> score -> END
"""

from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .tools import analyze_job_requirements, retrieve_cv_context, score_fit

TOOLS = [analyze_job_requirements, retrieve_cv_context, score_fit]
_LLM = None


def _get_llm():
    global _LLM
    if _LLM is None:
        import os
        _LLM = ChatAnthropic(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            api_key=os.environ["ANTHROPIC_API_KEY"],
        ).bind_tools(TOOLS)
    return _LLM

SYSTEM_PROMPT = """You are a job-fit evaluator for a candidate named Floryne Pierson.

Given a job description, you must:
1. Call analyze_job_requirements to extract what the job needs.
2. Call retrieve_cv_context with 2-3 targeted queries to pull the most relevant CV sections.
3. Call score_fit with the requirements and CV context to produce the final assessment.

Be thorough but efficient. After calling all three tools, summarise the result clearly."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def call_llm(state: AgentState) -> AgentState:
    messages = state["messages"]
    # Inject system prompt on first call
    if not any(isinstance(m, AIMessage) for m in messages):
        from langchain_core.messages import SystemMessage
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = _get_llm().invoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


tool_node = ToolNode(TOOLS)

graph_builder = StateGraph(AgentState)
graph_builder.add_node("llm", call_llm)
graph_builder.add_node("tools", tool_node)
graph_builder.add_edge(START, "llm")
graph_builder.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "llm")

graph = graph_builder.compile()


def evaluate_job(job_description: str) -> str:
    """Run the agent on a job description and return the final answer."""
    result = graph.invoke(
        {"messages": [HumanMessage(content=f"Evaluate this job posting:\n\n{job_description}")]}
    )
    # Return the last AI message that has no tool calls
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return msg.content
    return "No result."
