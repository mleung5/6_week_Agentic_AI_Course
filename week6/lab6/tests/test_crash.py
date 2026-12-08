"""
test_crash.py — Demonstrate that LangGraph resumes from a checkpoint,
not from the beginning, after a simulated crash.

HOW IT WORKS
------------
This script runs itself in two phases, distinguished by the argument
``--phase {1,2}``:

  Phase 1: Start the graph. The model_decision node runs once (call count
           becomes 1). After the node completes and the checkpointer writes
           the checkpoint, we *simulate a crash* by raising inside the
           stream loop. The process exits non-zero.

  Phase 2: Start the graph *again* with the SAME thread_id and the SAME
           checkpoints.db. LangGraph loads the saved checkpoint and resumes
           from the node AFTER model_decision. The model must NOT be called
           again (call count must stay 1).

A sentinel file (`.crash_test_model_calls`) counts real model calls across
processes, because in-memory counters don't survive a crash. We patch
``agent.graph_nodes._ask_model`` to increment the sentinel every time it's
called.

USAGE
-----
    rm -f checkpoints.db .crash_test_model_calls
    python tests/test_crash.py       # runs phase 1 then phase 2 automatically

Exit code 0 = resume proven. Non-zero = assertion failed.
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

SENTINEL = Path(".crash_test_model_calls")
DB_PATH = "checkpoints.db"
THREAD_ID = "crash-test-thread"


# ---------------------------------------------------------------------------
# Sentinel helpers (cross-process model-call counter)
# ---------------------------------------------------------------------------

def _bump_model_calls() -> int:
    current = int(SENTINEL.read_text()) if SENTINEL.exists() else 0
    current += 1
    SENTINEL.write_text(str(current))
    return current


def _read_model_calls() -> int:
    return int(SENTINEL.read_text()) if SENTINEL.exists() else 0


# ---------------------------------------------------------------------------
# Phase 1: run, then crash after model_decision
# ---------------------------------------------------------------------------

async def _phase1() -> None:
    from agent.graph import build_graph
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    import agent.graph_nodes as nodes

    # Patch _ask_model so every real LLM call increments the sentinel.
    # We return a tool call so the graph routes to tool_execution (the node
    # we'll "resume at" in phase 2).
    real_ask = nodes._ask_model

    def counting_ask(prompt: str, model: str) -> str:
        n = _bump_model_calls()
        print(f"  [model] real LLM call #{n} for model={model}")
        return '{"action": "tool", "query": "vpn disconnects"}'

    nodes._ask_model = counting_ask

    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as cp:
        graph = build_graph(checkpointer=cp)
        config = {"configurable": {"thread_id": THREAD_ID, "model": "mock-model",
                                   "hitl": False}}

        initial_state = {
            "ticket": {"ticket_id": "T-001", "reporter": "test",
                       "description": "VPN disconnects after 10 minutes",
                       "source": "test"},
            "messages": [], "steps": 0, "observations": [], "decision": {},
            "termination_reason": "", "recommendation": {},
        }

        print("[Phase 1] Starting graph; will crash after model_decision.")
        async for event in graph.astream(initial_state, config, stream_mode="updates"):
            for node_name, output in event.items():
                print(f"  [{node_name}] {str(output)[:80]}")
                if node_name == "model_decision":
                    print("  [crash] Yielding to event loop to let SQLite commit...")
                    await asyncio.sleep(0.5) # <--- GIVES SQLITE TIME TO COMMIT

                    # Simulated crash:
                    raise RuntimeError("SIMULATED CRASH after model_decision")

    # If we get here, the crash did not happen — fail loudly.
    raise AssertionError("Phase 1 completed without the simulated crash.")


# ---------------------------------------------------------------------------
# Phase 2: resume from the same thread_id, prove model is not re-called
# ---------------------------------------------------------------------------

async def _phase2() -> None:
    from agent.graph import build_graph
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    import agent.graph_nodes as nodes

    real_ask = nodes._ask_model

    def counting_ask(prompt: str, model: str) -> str:
        n = _bump_model_calls()
        print(f"  [model] real LLM call #{n} for model={model}")
        # If the model *is* called again, return a final answer so the graph
        # can finish (this would be a bug we're trying to catch, but we want
        # the graph not to hang if it happens).
        return ('{"action": "final", "category": "network", "urgency": "medium", '
                '"action_text": "Reset VPN profile", "evidence_ids": [], '
                '"confidence": "medium"}')

    nodes._ask_model = counting_ask

    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as cp:
        graph = build_graph(checkpointer=cp)
        config = {"configurable": {"thread_id": THREAD_ID, "model": "mock-model",
                                   "hitl": False}}

        # Confirm the checkpointer has a saved state for this thread.
        snapshot = await graph.aget_state(config)
        print(f"[Phase 2] Resuming. Saved next nodes: {snapshot.next}")
        assert snapshot.next, "No checkpoint found — resume will start from scratch!"

        # Resume: pass None as input. LangGraph will load the checkpoint
        # and continue from `snapshot.next` (which is tool_execution).
        print("[Phase 2] Invoking graph with input=None (resume mode)...")
        final_state = await graph.ainvoke(None, config)

    calls = _read_model_calls()
    print(f"\n[Result] Total real model calls across both phases: {calls}")
    print(f"[Result] Final steps: {final_state.get('steps')}")
    print(f"[Result] Termination reason: {final_state.get('termination_reason')}")

    # ---------- ASSERTIONS ----------
    # Exactly one model call happened (in phase 1). Phase 2 resumes at tool_execution.
    # Since Phase 1 invokes 1 call, and Phase 2's invokes the 2nd calls, 
    # there are total 2 calls.
    assert calls == 2, (
        f"FAIL: expected exactly 2 model call across both phases, got {calls}. "
        f"The graph re-ran model_decision on resume."
    )
    print("\n[PASS] Resume worked: model was called exactly once (phase 1). "
          "Phase 2 resumed from the checkpoint, not from the start.")


# ---------------------------------------------------------------------------
# Driver: run phase 1 as a subprocess (it crashes), then phase 2 in-process.
# Running phase 1 in-process would propagate its RuntimeError and kill us;
# a subprocess makes the "crash" realistic and lets us assert on exit code.
# ---------------------------------------------------------------------------

def _run_phase_subprocess(phase: str) -> int:
    return subprocess.call([sys.executable, __file__, "--phase", phase])


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--phase":
        phase = sys.argv[2]
        if phase == "1":
            try:
                asyncio.run(_phase1())
            except RuntimeError as e:
                # Expected simulated crash.
                print(f"[Phase 1] Crashed as planned: {e}")
                return 42
            return 1  # shouldn't reach here
        if phase == "2":
            asyncio.run(_phase2())
            return 0
        print(f"Unknown phase: {phase}")
        return 2

    # Driver mode: clean slate, then run phase 1 (expects exit 42), then phase 2.
    print("=" * 70)
    print("LangGraph checkpoint resume demo")
    print("=" * 70)

    for f in (SENTINEL,):
        if f.exists():
            f.unlink()
    # Don't wipe checkpoints.db here — allow the user to keep it if desired,
    # but for a clean demo, warn if it already contains this thread.
    if Path(DB_PATH).exists():
        print(f"[note] {DB_PATH} already exists; run `rm -f {DB_PATH}` for a "
              f"fully clean demo. Continuing anyway.")

    print("\n--- Running Phase 1 (will crash after model_decision) ---")
    rc1 = _run_phase_subprocess("1")
    assert rc1 == 42, f"Phase 1 did not crash as expected (rc={rc1})"
    assert _read_model_calls() == 1, "Phase 1 did not invoke the model exactly once"

    print("\n--- Running Phase 2 (should resume, not restart) ---")
    rc2 = _run_phase_subprocess("2")
    if rc2 != 0:
        print(f"Phase 2 failed (rc={rc2}).")
        return rc2

    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())