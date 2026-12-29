from langchain_openai import ChatOpenAI
from typing import List, Dict, Any


class ResearchAgent:
    """
    答案生成 Agent。
    基于检索到的文档生成答案。
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def generate(
            self,
            question: str,
            retrieved_docs: List[Dict[str, Any]],
            validation_reason: str = ""  # 如果是重新生成，传上次验证不通过的原因
    ) -> dict:
        """
        基于文档生成答案。

        返回: {"draft_answer": str, "context_used": str}
        """
        # 拼接文档内容
        docs_text = "\n\n---\n\n".join([
            f"[文档{i + 1} 来源:{doc.get('source', '未知')}]\n{doc['content']}"
            for i, doc in enumerate(retrieved_docs)
        ])

        # 如果有上一次验证不通过的原因，加入提示
        correction_hint = ""
        if validation_reason:
            correction_hint = f"""
            **⚠️ 上一版答案被驳回，驳回原因：** {validation_reason}
            请修正上述问题，重新生成答案。注意引用文档来源。"""

        prompt = f"""
        你是山西大学校园信息助手。请基于以下文档片段回答用户问题。

        要求：
        - 严格基于文档内容回答，不要编造文档中没有的信息
        - 如果文档信息不足以完整回答，请诚实说明
        - 回答要清晰、准确、有条理
        - 使用纯文本，不要使用 Markdown 格式（不要用 #、**、表格等标记）
        - 用自然的分段和换行组织内容
        - 控制在 300 字以内，简洁直接
        
        用户问题：{question}

        文档片段：
        {docs_text}
        {correction_hint}

        请生成答案："""

        response = self.llm.invoke(prompt)
        draft_answer = response.content.strip()

        return {
            "draft_answer": draft_answer,
            "context_used": docs_text
        }