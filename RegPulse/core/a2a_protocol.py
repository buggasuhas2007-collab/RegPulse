"""
A2A Protocol — Agent-to-Agent Communication
============================================
Defines the message schema (Agent Cards, A2AMessage) and the in-process
async message bus used by all agents to communicate.
"""

import asyncio
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AgentRole(str, Enum):
    SCANNING = "scanning_agent"
    REGX_RELEVANCE = "regx_relevance_agent"
    JURISDICTION = "jurisdiction_agent"
    TEAM_RELEVANCE = "team_relevance_agent"
    IMPACT_ANALYSIS = "impact_analysis_agent"
    ONBOARDING = "onboarding_agent"


class MessageStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentCard(BaseModel):
    """A2A Agent Card describing what an agent can do."""
    agent_id: str
    role: AgentRole
    description: str
    capabilities: List[str]
    accepts_from: List[AgentRole]


class A2AMessage(BaseModel):
    """Standard A2A message; task_id ties all agent hops together."""
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    from_agent: AgentRole
    to_agent: AgentRole
    status: MessageStatus = MessageStatus.PENDING
    payload: Dict[str, Any]
    error: Optional[str] = None


class A2ABus:
    """In-process async message bus with one asyncio.Queue per agent role."""

    def __init__(self):
        self._queues: Dict[str, asyncio.Queue] = {}
        self._agent_cards: Dict[str, AgentCard] = {}

    def register(self, role: AgentRole, card: AgentCard):
        """Register an agent and allocate its inbox queue."""
        self._queues[role.value] = asyncio.Queue()
        self._agent_cards[role.value] = card

    async def send(self, message: A2AMessage):
        """Put a message onto the target agent's queue."""
        target = message.to_agent.value
        if target not in self._queues:
            raise ValueError(
                f"[A2ABus] Agent '{target}' is not registered. "
                f"Registered: {list(self._queues.keys())}"
            )
        await self._queues[target].put(message)

    async def receive(self, role: AgentRole) -> A2AMessage:
        """Block until the next message arrives for this agent."""
        return await self._queues[role.value].get()

    def get_agent_card(self, role: AgentRole) -> Optional[AgentCard]:
        return self._agent_cards.get(role.value)

    @property
    def registered_agents(self) -> List[str]:
        return list(self._queues.keys())