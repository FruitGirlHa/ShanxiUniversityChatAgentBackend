from langchain_openai import ChatOpenAI


class Router:
    """路由 Agent：判断用户问题属于哪类任务"""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def classify(self, question: str) -> str:
        """判断问题类型，返回 'Redirect'、'RAG' 或 'ReAct'"""
        prompt = f"""
        你是山西大学问答系统的路由器。分析用户问题，判断属于以下哪一类：

        1. Redirect - 招生报考类
           涉及高考的招生报考信息查询，包括但不限于招生章程、招生政策、招生计划、历年分数、报考指南、录取规则等。
           例子："计算机专业去年在辽宁多少分"、"今年招生章程在哪看"、"580分能上山大吗"、"山大去年辽宁省录取分数线是多少"
        
        2. RAG - 校园百科类  
           涉及校园生活、设施、食宿、校史、体育、社团、排名等宏观或综合信息。
           例子："山西大学有几个校区"、"山大周边有什么好玩的"、"软科排名第几"、"山西大学现任校长是谁"
        
        3. ReAct - 其他类
           不属于以上两类的所有问题。包括但不限于专业详情、老师研究方向、学科建设、课程相关信息等。
           例子："哲学是什么等级"、"张靖教授的研究方向"、"算法与数据结构什么时候上课"
        
        只输出一个词：Redirect、RAG 或 ReAct。
        
        用户问题：{question}"""

        response = self.llm.invoke(prompt)
        result = response.content.strip()

        if result not in ("Redirect", "RAG", "ReAct"):
            return "ReAct"

        return result
