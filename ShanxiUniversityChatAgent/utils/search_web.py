from tavily import TavilyClient

from config import TAVILY_API_KEY

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


def search_web_tavily(query: str) -> str:
    """
    执行联网搜索，返回摘要 + 详细结果（每条内容最多2000字）
    """
    response = tavily_client.search(
        query,
        max_results=3,
        include_answer=True
    )

    parts = []

    # 1. 摘要
    if response.get('answer'):
        parts.append(f"【摘要】{response['answer']}")
        parts.append("")

    # 2. 详细结果
    for i, r in enumerate(response['results'], 1):
        # 截取最多2000个字符
        content = r['content']
        if len(content) > 2000:
            content = content[:2000] + "..."

        parts.append(f"【来源{i}】{r['title']}")
        parts.append(content)
        parts.append(f"链接：{r['url']}")
        parts.append("")

    return "\n".join(parts) if parts else "未找到相关信息"

if __name__ == "__main__":
    question = "山西大学的校歌是什么？"
    answer = search_web_tavily(question)
    print(answer)