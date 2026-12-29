from langchain_core.tools import tool
from utils.search_web import search_web_tavily

@tool
def search_web(query: str) -> str:
    """联网搜索最新信息，返回搜索结果原文"""
    # ReAct Agent场景 - 需要更多结果和原始数据
    return search_web_tavily(query)
