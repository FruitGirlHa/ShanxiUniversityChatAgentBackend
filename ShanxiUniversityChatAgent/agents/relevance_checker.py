from langchain_openai import ChatOpenAI
from typing import List, Dict, Any


class RelevanceChecker:
    """
    相关性检查 Agent。
    判断检索到的文档是否与用户问题相关。
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def check(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> dict:
        """
        检查检索结果是否相关。

        返回: {"is_relevant": bool, "reason": str}
        """
        # 拼接文档内容
        docs_text = "\n\n---\n\n".join([
            f"[文档{i + 1}] 来源:{doc.get('source', '未知')}\n{doc['content']}"
            for i, doc in enumerate(retrieved_docs)
        ])

        prompt = f"""
        你是一个相关性检查器。判断以下文档片段是否与用户问题相关，能否用来回答该问题。
        
        用户问题： {question}
        检索到的文档片段：
        {docs_text}
        
        请判断：
        - 如果文档包含足够信息可以回答问题，返回 "CAN_ANSWER"
        - 如果文档涉及话题但信息不完全，返回 "PARTIAL"
        - 如果文档完全不相关，返回 "NO_MATCH"
        
        请只回答一个标签：CAN_ANSWER、PARTIAL 或 NO_MATCH。"""

        response = self.llm.invoke(prompt)
        label = response.content.strip().upper()

        if "CAN_ANSWER" in label or "PARTIAL" in label:
            return {"is_relevant": True, "reason": label}
        else:
            return {"is_relevant": False, "reason": "NO_MATCH"}