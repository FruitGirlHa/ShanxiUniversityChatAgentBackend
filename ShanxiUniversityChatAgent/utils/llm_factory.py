from langchain_openai import ChatOpenAI
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
import httpx


def create_llm() -> ChatOpenAI:
    """创建 LLM 实例。所有需要 LLM 的地方统一从这里获取。"""
    return ChatOpenAI(
        model="deepseek-chat",
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL
    )
    # return ChatOpenAI(
    #     model="deepseek-chat",
    #     api_key=DEEPSEEK_API_KEY,
    #     base_url=DEEPSEEK_BASE_URL,
    #     http_client=httpx.Client(proxy="http://127.0.0.1:7890", verify=False)
    # )
