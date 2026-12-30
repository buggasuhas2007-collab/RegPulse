"""
Shared State
============
RegulationState is the single mutable object that flows through the pipeline.
"""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class TeamRelevanceResult(BaseModel):
    """Outcome of Team Relevance Agent analysis for one team."""
    team_id: str
    is_relevant: bool
    relevance_summary: str
    notification_sent: bool = False
    analysis_requested: bool = False


class RegulationState(BaseModel):
    """Shared mutable state for one regulation being processed."""
    task_id: str
    regulation_id: str
    regulation_name: str
    source_file: str
    collection_name: str = ""

    # Extracted metadata (Scanning Agent)
    issuing_body: Optional[str] = None
    effective_date: Optional[str] = None
    raw_summary: Optional[str] = None

    # RegX Relevance Agent
    is_regx_relevant: bool = False
    regx_relevance_reason: Optional[str] = None

    # Jurisdiction Agent
    matched_jurisdictions: List[str] = Field(default_factory=list)
    affected_teams: List[str] = Field(default_factory=list)

    # Team Relevance Agent (keyed by team_id)
    team_relevance: Dict[str, TeamRelevanceResult] = Field(default_factory=dict)

    # Raw chunks from Docling (first 20 stored for quick context)
    chunks: List[str] = Field(default_factory=list)


class StateStore:
    """In-memory registry of RegulationState objects keyed by task_id."""

    def __init__(self):
        self._store: Dict[str, RegulationState] = {}

    def set(self, state: RegulationState):
        self._store[state.task_id] = state

    def get(self, task_id: str) -> Optional[RegulationState]:
        return self._store.get(task_id)

    def all(self) -> List[RegulationState]:
        return list(self._store.values())

    def update(self, task_id: str, **kwargs):
        state = self._store.get(task_id)
        if state:
            for key, value in kwargs.items():
                setattr(state, key, value)