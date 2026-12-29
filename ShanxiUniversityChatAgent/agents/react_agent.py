from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage

from state import AgentState
from tools import REACT_TOOLS


REACT_SYSTEM_PROMPT = """You are a helpful AI assistant serving Shanxi University. You think step-by-step and use tools when needed.

When responding to queries:
1. First, think about what information you need.
2. Use available tools if you need accurate data or specific capabilities.Before using any tool, carefully read its description.
3. Provide clear, helpful, precise responses based on your reasoning and any tool results.
4. If you cannot provide an accurate answer, be honest about it. Do not make things up. Offer helpful alternatives when possible.

【输出格式要求】
- 请使用简体中文回复
- 回答使用纯文本，不要使用 Markdown 格式（不要用 #、**、|表格|、--- 等标记）
- 用自然的分段和换行组织内容，保持清晰易读
- 控制在 300 字以内，简洁直接

Always explain your thinking process to help users understand your approach.
But when delivering the final answer, do NOT include your internal reasoning steps. Only output the direct response to the user.
"""


class ReActAgent:
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self.tools = REACT_TOOLS
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        self.model_with_tools = llm.bind_tools(self.tools)
        self.system_prompt = SystemMessage(content=REACT_SYSTEM_PROMPT)

    def reason(self, state: AgentState) -> dict:
        messages = state["messages"]
        # 确保消息历史第一条是 SystemMessage，且不重复添加
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [self.system_prompt] + messages

        response = self.model_with_tools.invoke(messages)
        return {"messages": [response]}

    def act(self, state: AgentState) -> dict:
        last_message = state["messages"][-1]
        outputs = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_result = self.tools_by_name[tool_name].invoke(tool_args)
            outputs.append(
                ToolMessage(
                    content=str(tool_result),
                    name=tool_name,
                    tool_call_id=tool_call["id"]
                )
            )
        return {"messages": outputs}


