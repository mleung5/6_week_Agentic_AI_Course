"""
agent/graph_state.py — LangGraph State Schema
=============================================

WHY THIS FILE EXISTS:
LangGraph merges state updates from nodes. A TypedDict enforces type safety
across node boundaries and ensures the checkpointer can serialize state.

KEY DESIGN DECISION:
We store the ticket as a plain dict (not a Pydantic object). LangGraph's
checkpointer serializes state to disk; Pydantic objects can cause
serialization failures. Keep state = plain, serializable data.
"""

from typing import TypedDict, Annotated


class AgentState(TypedDict):
    # The ticket being triaged (plain dict, not Pydantic)
    ticket: dict

    # Number of loop iterations executed
    steps: int

    # Articles retrieved by the MCP tool
    observations: list

    # The model's latest decision (parsed JSON)
    decision: dict

    # Termination reason: final_answer, model_escalated, invalid_json, etc.
    termination_reason: str

    # The final Recommendation object (serialized as dict)
    recommendation: dict