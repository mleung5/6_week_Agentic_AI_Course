"""
agent/graph.py — LangGraph Definition
======================================

WHY THIS FILE EXISTS:
This is the orchestration layer. It defines the nodes, the edges, and the
routing logic. It replaces the manual for-loop from Lab 4.

THE GRAPH SHAPE:
  START → model_decision → (tool_execution → model_decision)* → final_answer → END
                          → fallback_node → END
"""

from langgraph.graph import StateGraph, START, END
from .graph_state import AgentState
from .graph_nodes import (
    model_decision_node,
    tool_execution_node,
    final_answer_node,
    fallback_node,
)


def route_after_decision(state: AgentState) -> str:
    """
    CONDITIONAL EDGE: Decide where to go after the model makes a decision.
    """
    termination = state.get("termination_reason", "")
    decision = state.get("decision", {})
    action = decision.get("action", "")

    # If the model explicitly chose to escalate, or we hit a bound
    if termination in ("max_steps_exceeded", "invalid_json", "invalid_tool_args", "tool_failed"):
        return "fallback"

    if action == "escalate":
        return "fallback"

    if action == "tool":
        return "tool_execution"

    if action == "final":
        return "final_answer"

    # Unrecognized action — fallback
    return "fallback"


def route_after_validation(state: AgentState) -> str:
    """
    CONDITIONAL EDGE: After final_answer_node, check if validation passed.
    """
    termination = state.get("termination_reason", "")

    if termination == "final_answer":
        return END
    else:
        return "fallback"


def build_graph(checkpointer=None):
    """
    Build and compile the LangGraph.
    
    WHY THE CHECKPOINTER PARAMETER IS OPTIONAL:
    For stateless evaluation runs (Lab 6 runner), we pass checkpointer=None.
    For interactive CLI runs (Lab 6 CLI), we pass AsyncSqliteSaver so the 
    graph can persist state and pause for human-in-the-loop.
    """
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("model_decision", model_decision_node)
    builder.add_node("tool_execution", tool_execution_node)
    builder.add_node("final_answer", final_answer_node)
    builder.add_node("fallback", fallback_node)

    # Entry point
    builder.add_edge(START, "model_decision")

    # After model decision, route based on action
    builder.add_conditional_edges(
        "model_decision",
        route_after_decision,
        {
            "tool_execution": "tool_execution",
            "final_answer": "final_answer",
            "fallback": "fallback",
        }
    )

    # After tool execution, loop back to model decision
    builder.add_edge("tool_execution", "model_decision")

    # After final answer validation, either end or fallback
    builder.add_conditional_edges(
        "final_answer",
        route_after_validation,
        {
            END: END,
            "fallback": "fallback",
        }
    )

    # Fallback always ends
    builder.add_edge("fallback", END)

    # Compile the graph. If checkpointer is None, it runs stateless.
    # If a checkpointer is provided (e.g., AsyncSqliteSaver), it persists.
    return builder.compile(checkpointer=checkpointer)