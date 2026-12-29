from langchain_openai import ChatOpenAI
from utils.search_web import search_web_tavily


class WebSearcher:
    """联网搜索 Agent：搜索 + 基于结果生成答案"""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def search_and_answer(self, question: str) -> str:
        search_results = search_web_tavily(question)

        prompt = f"""
        基于以下联网搜索结果回答用户问题。请注明信息来源。

        用户问题：{question}
        
        搜索结果：
        {search_results}
        
        要求：
        - 忽略搜索结果中的无关内容（如导航菜单、版权声明、编辑历史、广告等），只提取与问题直接相关的核心信息
        - 回答准确、完整、不得编造
        - 风格简洁明了，不要重复或废话
        - 如果问题涉及具体内容（如歌词、条文、数据等），请完整引用
        - 控制篇幅，避免冗长，但不要因为追求简短而遗漏关键信息
        - 回答末尾统一列出主要参考来源，不要在正文中穿插标注"""

        return self.llm.invoke(prompt).content.strip()


if __name__ == "__main__":
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key="sk-87df108c20d246138c41261e944ea23a",
        base_url="https://api.deepseek.com/v1"
    )
    question = "山西大学的校歌是什么？"
    answer = WebSearcher(llm).search_and_answer(question)
    print(answer)