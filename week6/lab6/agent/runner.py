"""
agent/runner.py — Evaluation Adapter for LangGraph
==================================================

WHY THIS FILE EXISTS:
The evaluation harness (`eval/run_eval.py`) expects a function with a specific
signature that returns `(Recommendation, trace_dict)`. LangGraph returns a
complex state object and streams events.

This runner acts as an adapter. It hides the LangGraph complexity from the
evaluation harness.

IMPORTANT DESIGN DECISION:
We explicitly pass `checkpointer=None` to the graph. Evaluation runs must be
stateless and autonomous. If we used a checkpointer, the graph would pause
for human input (HITL) on escalation cases, hanging the automated batch run.
"""

from shared.schemas import Ticket, Recommendation
from agent.graph import build_graph

async def run_graph_with_trace(ticket_dict: dict, model: str):
    """
    Runs the LangGraph agent for a single ticket and returns (Recommendation, trace).
    
    This is the function the evaluation harness will call.
    """
    # Build a fresh, stateless graph for this single run.
    graph = build_graph(checkpointer=None)
    
    # Use a unique thread ID (even though stateless, it's good practice)
    config = {
        "configurable": {
            "thread_id": f"eval-{ticket_dict['ticket_id']}",
            "model": model,
            "hitl": False  # Explicitly disable HITL during evaluation
        }
    }
    
    initial_state = {
        "ticket": ticket_dict,
        "steps": 0,
        "observations": [],
        "decision": {},
        "termination_reason": "",
        "recommendation": {},
    }

    try:
        # Run the graph to completion.
        # We use ainvoke because we don't need streaming during evaluation.
        final_state = await graph.ainvoke(initial_state, config)
        
        rec_dict = final_state.get("recommendation")
        if not rec_dict:
            # If the graph failed to produce a recommendation, force a fallback
            rec = Recommendation(
                ticket_id=ticket_dict["ticket_id"],
                category="unknown",
                urgency="medium",
                action="Escalation fallback due to missing recommendation.",
                evidence_ids=[],
                confidence="low",
                escalate=True,
                termination_reason="escalation"
            )
        else:
            rec = Recommendation(**rec_dict)

        # The evaluation harness expects a trace dict with "retrieved_ids".
        retrieved_ids = [o["article_id"] for o in final_state.get("observations", [])]
        trace = {
            "steps": final_state.get("steps", 0),
            "retrieved_ids": retrieved_ids,
            "termination_reason": final_state.get("termination_reason", "unknown")
        }

        return rec, trace

    except Exception as e:
        # PRINT THE REAL ERROR TO THE TERMINAL
        import traceback
        traceback.print_exc()

        # If the graph crashes entirely, return a safe fallback
        rec = Recommendation(
            ticket_id=ticket_dict["ticket_id"],
            category="unknown",
            urgency="medium",
            action=f"Graph execution failed: {str(e)}",
            evidence_ids=[],
            confidence="low",
            escalate=True,
            termination_reason="escalation"
        )
        return rec, {"error": str(e), "retrieved_ids": []}