"""
app/cli_graph.py — LangGraph CLI with Streaming and HITL
=========================================================

WHY THIS FILE EXISTS:
This demonstrates three LangGraph capabilities:
1. Streaming (node-by-node execution updates)
2. Human-in-the-loop (approval gates)
3. Checkpointing (persistence and resume)

USAGE:
    # Stateless, fast run (no checkpoint, no streaming)
    python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --model qwen3:8b

    # Enable persistence only (no HITL)
    python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --checkpoint

    # Enable HITL (forces SQLite checkpointing automatically)
    python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --hitl

    # Enable streaming to see node transitions
    python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --stream
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.graph import build_graph
from langgraph.types import Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


async def _handle_interrupt_and_resume(graph, config, interrupt_payload):
    """
    Prompt the human for a decision and resume the graph.

    This is factored out so the driver loop can call it repeatedly
    if the graph interrupts more than once (e.g., future nodes that also
    call interrupt()). Today only fallback_node interrupts, but this keeps
    the driver robust to graph evolution.

    Returns the updated final state after resume.
    """
    print(f"\n[HITL] Graph paused for approval:")
    print(f"  Reason: {interrupt_payload.get('reason')}")
    print(f"  Ticket: {interrupt_payload.get('ticket_id')}")

    human_input = input("  Approve escalation? (y/n): ").strip().lower()
    decision = "approve" if human_input == "y" else "reject"

    return await graph.ainvoke(Command(resume=decision), config)


async def triage_one(ticket_dict: dict, graph, thread_id: str, model: str,
                     stream: bool, hitl: bool):
    """
    Run the graph for one ticket.

    STREAMING EXPLAINED:
    If stream is True, we use graph.astream() to yield node updates as they happen.
    If stream is False, we use graph.ainvoke() to run the graph in one go.

    `hitl` is threaded in from args and passed via config so nodes can branch on it. 
    No hardcoded literal.
    """
    config = {
        "configurable": {
            "thread_id": thread_id,
            "model": model,
            # Pass the HITL flag to the nodes via config
            "hitl": hitl,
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

    print(f"\n--- Processing Ticket {ticket_dict['ticket_id']} ---")

    if stream:
        # --- STREAMING MODE ---
        pending_resume = initial_state
        while True:
            interrupted_payload = None
            async for event in graph.astream(pending_resume, config, stream_mode="updates"):
                for node_name, node_output in event.items():
                    if node_name == "__interrupt__":
                        interrupted_payload = node_output[0].value
                        break
                    print(f"  [{node_name}] {json.dumps(node_output, default=str)[:100]}...")
                if interrupted_payload is not None:
                    break

            if interrupted_payload is None:
                # Graph ran to completion without another interrupt.
                break

            # Handle this interrupt, then loop in case the graph interrupts again after resume.
            await _handle_interrupt_and_resume(graph, config, interrupted_payload)
            pending_resume = None  # Subsequent resumes use Command(resume=...)
    else:
        # --- BATCH MODE (No Streaming) ---
        final_state = await graph.ainvoke(initial_state, config)

        # Loop until no more interrupts.
        while "__interrupt__" in final_state:
            interrupt_data = final_state["__interrupt__"][0].value
            final_state = await _handle_interrupt_and_resume(graph, config, interrupt_data)

        rec = final_state.get("recommendation", {})
        reason = final_state.get("termination_reason", "?")
        print(f"Result: {rec.get('category', 'unknown')} | "
              f"Urgency: {rec.get('urgency', 'low')} | "
              f"Escalate: {rec.get('escalate', False)} | Reason: {reason}")


async def main_async(args):
    # Load tickets
    tickets = []
    with open(args.ticket_file) as f:
        for line in f:
            if line.strip():
                tickets.append(json.loads(line))

    # Checkpointer selection: SQLite is used when EITHER --checkpoint or
    # --hitl is present. There is no in-memory fallback — HITL always
    # requires persistence, and we standardize on SQLite for both flags.
    use_sqlite = args.checkpoint or args.hitl

    if args.hitl and not args.checkpoint:
        print("[Config] HITL enabled → SQLite checkpointing auto-enabled.")

    if use_sqlite:
        if args.checkpoint and not args.hitl:
            print("[Config] Checkpointing enabled (persisting to checkpoints.db).")
        elif args.checkpoint and args.hitl:
            print("[Config] Checkpointing and HITL enabled (persisting to checkpoints.db).")

        async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
            graph = build_graph(checkpointer=checkpointer)
            for ticket_dict in tickets:
                thread_id = f"ticket-{ticket_dict['ticket_id']}"
                await triage_one(ticket_dict, graph, thread_id,
                                 args.model, args.stream, args.hitl)
    else:
        print("[Config] Checkpointing disabled (stateless run).")
        graph = build_graph(checkpointer=None)
        for ticket_dict in tickets:
            thread_id = f"ticket-{ticket_dict['ticket_id']}"
            await triage_one(ticket_dict, graph, thread_id,
                             args.model, args.stream, args.hitl)

    print(f"\nProcessed {len(tickets)} tickets.")


def main():
    parser = argparse.ArgumentParser(description="LangGraph Ticket Triage CLI")
    parser.add_argument("--ticket-file", required=True, help="Path to JSONL ticket file")
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model identifier")

    # Feature flags
    parser.add_argument("--checkpoint", action="store_true",
                        help="Enable SQLite persistence (checkpointing only)")
    parser.add_argument("--hitl", action="store_true",
                        help="Enable human-in-the-loop (auto-enables SQLite checkpointing)")
    parser.add_argument("--stream", action="store_true",
                        help="Stream the graph execution node by node")

    args = parser.parse_args()

    # Run the async main loop
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()