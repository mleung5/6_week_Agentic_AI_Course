#######################################################
## By utilizing Pydantic schemas, you can force an LLM to reply in a strict 
## JSON format that perfectly matches your model fields. If the LLM misses a
## required field, Pydantic will instantly catch it, allowing your agent 
## loop to retry or handle the error gracefully without crashing your system.
#######################################################

from pydantic import BaseModel, Field
from typing import Literal, Optional

class Ticket(BaseModel):
    ticket_id: str
    reporter: str
    description: str = Field(min_length=3, max_length=2000)
    source: str

class KnowledgeArticle(BaseModel):
    article_id: str
    title: str
    body: str

class ToolCall(BaseModel):
    name: Literal["lookup_knowledge"]
    query: str = Field(min_length=2, max_length=200)

class Recommendation(BaseModel):
    ticket_id: str
    category: str
    urgency: Literal["low", "medium", "high"]
    action: str
    evidence_ids: list[str]
    confidence: Literal["low", "medium", "high"]
    escalate: bool
    termination_reason: Literal["final_answer", "fallback", "escalation"]
