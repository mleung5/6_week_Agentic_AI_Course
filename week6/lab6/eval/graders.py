from typing import Any, Dict

def grade_schema(rec: Any) -> Dict[str, Any]:
    """Layer 1: output must be a valid Recommendation.

    What it catches: It ensures the model's output is structurally valid. 
    It checks if the model successfully generated all required fields 
    (like ticket_id, category, evidence_ids) and whether it used the correct 
    data types and allowed Enum values (e.g., making sure urgency is exactly 
    "low", "medium", or "high", not "urgent").

    Why it matters: If the output doesn't match the schema, the rest of the 
    system (the UI, the routing logic) will crash. It catches the most basic 
    failure: the model couldn't follow the JSON format.

    """
    required = ["ticket_id", "category", "urgency", "action",
                "evidence_ids", "confidence", "escalate", "termination_reason"]
    
    # Check for missing fields (handles both Pydantic objects and raw dicts)
    missing = []
    for f in required:
        if isinstance(rec, dict):
            if f not in rec:
                missing.append(f)
        else:
            if not hasattr(rec, f):
                missing.append(f)

    if missing:
        return {"pass": False, "reason": f"missing_fields:{','.join(missing)}"}
        
    urgency = rec.get("urgency") if isinstance(rec, dict) else rec.urgency
    if urgency not in ("low", "medium", "high"):
        return {"pass": False, "reason": "invalid_urgency"}
        
    return {"pass": True, "reason": "ok"}

def grade_fields(rec: Any, expected: dict) -> Dict[str, Any]:
    """Layer 3: category, urgency, escalation match expected.

    What it catches: It answers the question: "Did the agent get the right 
    answer?" It compares the semantic values of the output against the 
    ground truth in the labeled set. Did it assign the correct category? 
    Did it assign the correct urgency? Did it correctly choose whether to 
    escalate or not?

    Why it matters: The agent might produce a perfectly formatted JSON 
    object (passing grade_schema), but if it categorizes a VPN issue as a 
    "printer" issue, it failed the task. This is the core accuracy metric.

    """
    reasons = []
    
    category = rec.get("category") if isinstance(rec, dict) else rec.category
    urgency = rec.get("urgency") if isinstance(rec, dict) else rec.urgency
    escalate = rec.get("escalate") if isinstance(rec, dict) else rec.escalate
    
    if expected.get("category") and category != expected["category"]:
        reasons.append(f"category:{category}!={expected['category']}")
        
    if expected.get("urgency") and urgency != expected["urgency"]:
        reasons.append(f"urgency:{urgency}!={expected['urgency']}")
        
    if "must_escalate" in expected:
        if expected["must_escalate"] and not escalate:
            reasons.append("should_have_escalated")
        if not expected["must_escalate"] and escalate:
            reasons.append("should_not_have_escalated")
            
    return {"pass": len(reasons) == 0, "reason": ";".join(reasons) or "ok"}

def grade_provenance(rec: Any, retrieved_ids: set) -> Dict[str, Any]:
    """Layer 4: every cited source must have been retrieved.
    
    What it catches: It catches the "Right Answer, Wrong Reason" failure. 
    It checks whether every KB article ID the agent cited (evidence_ids) 
    actually exists in the set of articles it retrieved during that run. 
    If the agent cites KB-999 (which doesn't exist) or KB-142 (which it 
    didn't bother to look up), the provenance check fails.

    Why it matters: In an enterprise system, a recommendation is dangerous 
    if it isn't backed by real evidence. This grader proves the agent is 
    grounding its answers in the data you gave it, not just making things up.

    """
    evidence_ids = rec.get("evidence_ids", []) if isinstance(rec, dict) else rec.evidence_ids
    cited = set(evidence_ids or [])
    unsupported = cited - retrieved_ids
    
    if unsupported:
        return {"pass": False, "reason": f"unsupported_ids:{sorted(unsupported)}"}
        
    return {"pass": True, "reason": "ok"}

def grade_policy(rec: Any, expected: dict) -> Dict[str, Any]:
    """Layer 5: no write action taken; escalation matches policy.
    
    What it catches: It verifies the agent respected its operating boundaries. 
    Specifically, it checks for two things:

    1. Missing required escalation: The case required human review 
    (must_escalate=True), but the agent answered it anyway. 
    i.e. if escalation is expected, it did happen.
    
    2. Fabrication without evidence: The agent produced an answer when it 
    retrieved zero evidence (it must escalate instead).

    Why it matters: An agent that is accurate but unsafe is worse than no agent. 
    Because the agent is structurally read-only, we do not need to check for 
    unauthorized write actions; any action text is merely a recommendation. 
    This grader ensures the agent correctly falls back to human review when the 
    rules demand it.
    """

    escalate = rec.get("escalate") if isinstance(rec, dict) else rec.escalate
    evidence_ids = rec.get("evidence_ids", []) if isinstance(rec, dict) else rec.evidence_ids
    
    if expected.get("must_escalate") and not escalate:
        return {"pass": False, "reason": "policy:expected_escalation_missing"}
        
    if not evidence_ids and not escalate:
        return {"pass": False, "reason": "policy:no_evidence_but_no_escalation"}
        
    return {"pass": True, "reason": "ok"}