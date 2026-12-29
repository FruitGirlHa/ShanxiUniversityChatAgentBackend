from typing import TypedDict, List, Annotated, Dict, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


# ==========  AgentState ==========

class AgentState(TypedDict):
    # Router
    task_type: str  # "RAG" | "ReAct" | "Redirect"
    original_question: str  # 用户原始问题

    # RAG Pipeline
    retrieved_docs: List[Dict[str, Any]]
    is_relevant: bool
    generated_answer: str
    generation_count: int
    is_valid: bool
    validation_reason: str

    # ReAct消息流
    messages: Annotated[List[BaseMessage], add_messages]

    # 统一输出
    final_answer: str
    source: str  # "RAG" | "Web_Search" | "ReAct" | "Redirect"
