"""
Agent2Agent Message Protocol
Standardized format for agent communication
"""
from typing import TypedDict, Literal, Optional
from datetime import datetime

class AgentMessage(TypedDict):
    """Standard message format for communication between agents"""
    from_agent: str
    to_agent: str
    message_type: Literal["request","response","notification","error"]
    task: str
    data: dict
    timestamp: str
    message_id: str
    correlation_id: Optional[str]


def create_message(
    from_agent: str,
    to_agent: str,
    message_type: str,
    task: str,
    data: dict,
    correlation_id: Optional[str] = None,
) -> AgentMessage:
    """Create a new message"""
    return {
        "from_agent": from_agent,
        "to_agent": to_agent,
        "message_type": message_type,
        "task": task,
        "data": data,
        "timestamp": datetime.now().isoformat(),
        "message_id": f"msg_{datetime.now().timestamp()}",
        "correlation_id": correlation_id,
    }