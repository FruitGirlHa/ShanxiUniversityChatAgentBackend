# ReAct Agent 用的
from tools.kg_tool import query_knowledge_graph
from tools.search_web_tool import search_web

REACT_TOOLS = [query_knowledge_graph, search_web]
