"""
tests/test_schemas.py — Pydantic Data Model Tests
=================================================

WHY THIS FILE EXISTS:
To verify that the Pydantic models strictly enforce the taxonomy, data types,
and allowed values (Enums). It catches schema drift before the agent even runs.

If an LLM or a developer tries to pass an invalid urgency (e.g., "urgent" 
instead of "high") or a description that is too short, these tests ensure 
the application fails fast and clearly.

USAGE
-----
    # Run all tests in this file using the pytest runner
    pytest tests/test_schemas.py

    # Or run the entire test suite
    pytest tests/

Exit code 0 = all tests passed. Non-zero = one or more assertions failed.
"""

import pytest
from pydantic import ValidationError
from shared.schemas import Ticket, Recommendation

def test_ticket_validation():
    # Valid ticket
    t = Ticket(ticket_id="T-1", reporter="alice", description="My VPN is broken.", source="service_desk")
    assert t.ticket_id == "T-1"

    # Invalid ticket (description too short)
    with pytest.raises(ValidationError):
        Ticket(ticket_id="T-2", reporter="bob", description="ab", source="service_desk")

def test_recommendation_enum_strictness():
    # Valid recommendation
    r = Recommendation(
        ticket_id="T-1", category="network", urgency="high", 
        action="Fix it", evidence_ids=["KB-1"], confidence="high", 
        escalate=False, termination_reason="final_answer"
    )
    assert r.urgency == "high"

    # Invalid recommendation (urgency not in the allowed enum)
    with pytest.raises(ValidationError):
        Recommendation(
            ticket_id="T-1", category="network", urgency="urgent", # <--- Invalid enum
            action="Fix it", evidence_ids=["KB-1"], confidence="high", 
            escalate=False, termination_reason="final_answer"
        )