"""
Shared state for multi-agent RAG system
"""
from typing import TypedDict

class MultiAgentState(TypedDict):
    """State for each agent"""
    # User query
    user_query: str
    # messages between agents (custom A2A protocol format)
    agent_messages: list
    # rag components
    retrieved_context: str
    retrieved_documents: list[str]
    #processing results
    summary: str
    final_answer: str
    # metadata
    current_agent: str     # which agent is currently processing the query
    workflow_status: str   # "initializing", "retrieving", "processing", "answering", "completed", "error"