# Shanxi University Campus Q&A System 2.0

An LLM-powered multi-agent Q&A system for Shanxi University campus queries.

## Architecture
- Intent Router: 将用户问题分为三条路径（RAG / ReAct / Redirect）
- Hybrid RAG Pipeline: BM25 + Chroma 混合检索 + 三级校验（Checker → Researcher → Verifier）+ 联网兜底
- ReAct Agent: 绑定 Neo4j 知识图谱查询与 Tavily 联网搜索，自主决策调用

## Tech Stack
Python · Flask · LangGraph · LangChain  · Chroma · BM25 · Tavily · Neo4j

## How to Run
1. 配置 .env（DEEPSEEK_API_KEY, TAVILY_API_KEY, NEO4J_*）
2. 构建检索器保存到本地：python retriever/build_retriever.py
3. 启动服务：python app.py

## Attribution
Thanks to IBM for the [IBM Agentic AI Hands-On Course](https://techxchange.skillsnetwork.site/learn/agentic-ai-hands-on). This project was inspired by and partially adapted from several hands-on projects in it.
