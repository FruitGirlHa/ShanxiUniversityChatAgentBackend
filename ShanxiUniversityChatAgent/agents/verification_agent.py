from langchain_openai import ChatOpenAI
from typing import List, Dict, Any


class VerificationAgent:
    """
    答案验证 Agent。
    检查生成的答案是否基于文档，有无编造。
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def check(self, answer: str, retrieved_docs: List[Dict[str, Any]]) -> dict:
        """
        验证答案。

        返回: {"is_valid": bool, "reason": str}
        """
        # 拼接文档内容
        docs_text = "\n\n---\n\n".join([
            f"[文档{i + 1}] 来源:{doc.get('source', '未知')}\n{doc['content']}"
            for i, doc in enumerate(retrieved_docs)
        ])

        prompt = f"""
        你是一个答案验证器。检查生成的答案是否严格基于提供的文档片段。
        
        文档片段：
        {docs_text}
        
        生成的答案：
        {answer}
        
        请按以下格式验证（每行一条）：
        Supported: YES/NO（答案是否有文档支撑）
        Unsupported Claims: [列出无支撑的声明，用逗号分隔，没有则填None]
        Contradictions: [列出与文档矛盾的内容，用逗号分隔，没有则填None]
        Relevant: YES/NO（答案是否直接回答了问题）
        
        请严格按照以上格式回复。"""

        response = self.llm.invoke(prompt)
        report = response.content.strip()

        # 解析验证报告
        is_valid = "Supported: YES" in report and "Relevant: YES" in report
        has_contradictions = "Contradictions:" in report and "None" not in \
                             report.split("Contradictions:")[1].split("\n")[0]

        return {
            "is_valid": is_valid and not has_contradictions,
            "reason": report
        }