"""
tests/test_graph.py — LangGraph Node and Routing Tests
======================================================

WHY THIS FILE EXISTS:
We need to test the LangGraph orchestration (routing, state updates, termination)
without waiting for a 15-second LLM call or spinning up the MCP server.

These tests use `unittest.mock` to fake the LLM and MCP responses.
They verify that the graph routes the state correctly.

USAGE
-----
    # Run all tests in this file using the pytest runner
    pytest tests/test_graph.py

    # Or run the entire test suite
    pytest tests/

Exit code 0 = all tests passed. Non-zero = one or more assertions failed.
"""

import pytest
from unittest.mock import patch, AsyncMock
from agent.graph import build_graph, route_after_decision, route_after_validation
from agent.graph_state import AgentState


# ==========================================
# UNIT TESTS: ROUTING LOGIC (The Edges)
# ==========================================

def test_route_after_decision_tool():
    """If the action is 'tool', route to tool_execution."""
    state = {"decision": {"action": "tool"}, "termination_reason": ""}
    assert route_after_decision(state) == "tool_execution"

def test_route_after_decision_final():
    """If the action is 'final', route to final_answer."""
    state = {"decision": {"action": "final"}, "termination_reason": ""}
    assert route_after_decision(state) == "final_answer"

def test_route_after_decision_escalate():
    """If the action is 'escalate', route to fallback."""
    state = {"decision": {"action": "escalate"}, "termination_reason": ""}
    assert route_after_decision(state) == "fallback"

def test_route_after_decision_bounds():
    """If a bound is hit (max steps, invalid JSON), route to fallback."""
    state = {"decision": {}, "termination_reason": "max_steps_exceeded"}
    assert route_after_decision(state) == "fallback"
    
    state = {"decision": {}, "termination_reason": "invalid_json"}
    assert route_after_decision(state) == "fallback"

def test_route_after_validation_pass():
    """If provenance passed, route to END (represented as '__end__')."""
    state = {"termination_reason": "final_answer"}
    # In LangGraph, END is a special string constant. We can just check it returns END.
    assert route_after_validation(state) == "__end__"

def test_route_after_validation_fail():
    """If provenance failed, route to fallback."""
    state = {"termination_reason": "unsupported_evidence"}
    assert route_after_validation(state) == "fallback"


# ==========================================
# INTEGRATION TESTS: GRAPH EXECUTION
# ==========================================

@pytest.mark.asyncio
async def test_graph_max_steps_fallback():
    """
    If the model loops forever, the graph should hit MAX_STEPS and route to fallback.
    We mock the model to always return "tool".
    """
    graph = build_graph(checkpointer=None)
    
    # Mock the _ask_model function to always return a tool call
    with patch("agent.graph_nodes._ask_model") as mock_model:
        mock_model.return_value = '{"action": "tool", "query": "test"}'
        
        # Mock the MCP tool execution to return an empty list
        with patch("agent.graph_nodes.tool_execution_node") as mock_tool_node:
            mock_tool_node.return_value = {"observations": [], "termination_reason": ""}
            
            initial_state = {
                "ticket": {"ticket_id": "T-1", "reporter": "test", "description": "test", "source": "test"},
                "steps": 0, "observations": [],
                "decision": {}, "termination_reason": "", "recommendation": {}
            }
            
            config = {"configurable": {"model": "mock-model", "hitl": False}}
            
            # Run the graph
            final_state = await graph.ainvoke(initial_state, config)
            
            # Assert it hit the max steps bound
            assert final_state["termination_reason"] == "max_steps_exceeded"
            assert final_state["recommendation"]["category"] == "unknown"
            assert final_state["recommendation"]["escalate"] is True


@pytest.mark.asyncio
async def test_graph_happy_path():
    """
    Test a full successful run: Model searches -> Model answers -> Validation passes -> END.
    We mock the model to return a tool call on step 1, and a final answer on step 2.
    """
    graph = build_graph(checkpointer=None)
    
    # Mock the model to return a tool call first, then a final answer
    with patch("agent.graph_nodes._ask_model") as mock_model:
        mock_model.side_effect = [
            '{"action": "tool", "query": "vpn"}',
            '{"action": "final", "category": "network", "urgency": "medium", "action_text": "Fix VPN", "evidence_ids": ["KB-101"], "confidence": "high"}'
        ]
        
        # Mock the MCP tool to return a valid article
        with patch("agent.graph_nodes.tool_execution_node") as mock_tool_node:
            mock_tool_node.return_value = {
                "observations": [{"article_id": "KB-101", "title": "VPN Fix", "body": "Reset it."}],
                "termination_reason": ""
            }
            
            initial_state = {
                "ticket": {"ticket_id": "T-1", "reporter": "test", "description": "VPN broken", "source": "test"},
                "steps": 0, "observations": [],
                "decision": {}, "termination_reason": "", "recommendation": {}
            }
            
            config = {"configurable": {"model": "mock-model", "hitl": False}}
            
            final_state = await graph.ainvoke(initial_state, config)
            
            # Assert it finished successfully
            assert final_state["termination_reason"] == "final_answer"
            assert final_state["recommendation"]["category"] == "network"
            assert final_state["recommendation"]["escalate"] is False