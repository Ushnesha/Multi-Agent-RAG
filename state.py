"""
Shared state for multi-agent RAG system
"""
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class MultiAgentState(TypedDict):
    """State for each agent"""
    # User query
    user_query: str
    # messgaes between agents
    agent_messages: Annotated[list, add_messages]
    # rag components
    retrieved_context: str
    retrieved_documents: list[str]
    #processing results
    summary: str
    final_answer: str
    # metadata
    current_agent: str     # which agent is currently processing the query
    workflow_status: str   # "initializing", "retrieving", "processing", "answering", "completed", "error"