from typing import Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI

from agents.react_agent import ReActAgent
from agents.relevance_checker import RelevanceChecker
from agents.research_agent import ResearchAgent
from agents.router import Router
from agents.verification_agent import VerificationAgent
from agents.web_searcher import WebSearcher
from state import AgentState


# ==========  AgentWorkflow ==========

class AgentWorkflow:
    def __init__(self, llm: ChatOpenAI, hybrid_retriever: EnsembleRetriever):
        self.llm = llm
        self.router = Router(self.llm)
        self.retriever = hybrid_retriever  # 初始化检索器
        self.relevance_checker = RelevanceChecker(self.llm)
        self.researcher = ResearchAgent(self.llm)
        self.verifier = VerificationAgent(self.llm)
        self.web_searcher = WebSearcher(self.llm)

        self.react_agent = ReActAgent(self.llm)

        self.compiled_workflow = self.build_workflow()

    # ========== 图构建 ==========
    def build_workflow(self):
        """Create and compile the multi-agent workflow."""
        workflow = StateGraph(AgentState)

        # 路由节点
        workflow.add_node("router", self.router_node)
        # Redirect节点
        workflow.add_node("admission_redirect", self.admission_redirect_node)
        # RAG相关节点
        workflow.add_node("retrieve_docs", self.retrieve_docs_node)
        workflow.add_node("check_relevance", self.check_relevance_node)
        workflow.add_node("research", self.research_node)
        workflow.add_node("verify", self.verify_node)
        workflow.add_node("web_search_fallback", self.web_search_fallback_node)
        # ReAct相关节点
        workflow.add_node("react_agent", self.react_agent_node)
        workflow.add_node("react_tools", self.react_tools_node)
        # 最终答案节点
        workflow.add_node("final_output", self.final_output_node)

        # ---- 入口 ----
        workflow.set_entry_point("router")

        # ---- Router 分支 ----
        workflow.add_conditional_edges(
            "router",
            self.router_decision,
            {
                "admission_redirect": "admission_redirect",
                "retrieve_docs": "retrieve_docs",
                "react_agent": "react_agent"
            }
        )

        # ---- RAG Pipeline ----
        workflow.add_edge("retrieve_docs", "check_relevance")

        workflow.add_conditional_edges(
            "check_relevance",
            self.after_relevance_check,
            {
                "research": "research",
                "web_search_fallback": "web_search_fallback"
            }
        )

        workflow.add_edge("research", "verify")

        workflow.add_conditional_edges(
            "verify",
            self.after_verify,
            {
                "final_output": "final_output",
                "research": "research",
                "web_search_fallback": "web_search_fallback"
            }
        )

        # ---- ReAct 循环 ----
        workflow.add_conditional_edges(
            "react_agent",
            self.should_continue_react,
            {
                "continue": "react_tools",
                "end": "final_output"
            }
        )
        workflow.add_edge("react_tools", "react_agent")

        # ---- 统一出口 ----
        workflow.add_edge("admission_redirect", "final_output")
        workflow.add_edge("web_search_fallback", "final_output")
        workflow.add_edge("final_output", END)

        return workflow.compile()

    # ========== Router 节点 ==========
    def router_node(self, state: AgentState) -> dict:
        """入口路由：判断 task_type"""
        question = state["original_question"]
        task_type = self.router.classify(question)

        return {
            "task_type": task_type
        }

    def router_decision(self, state: AgentState) -> Literal["admission_redirect", "retrieve_docs", "react_agent"]:
        """Router 后的分支决策"""
        task_type = state["task_type"]
        if task_type == "Redirect":
            return "admission_redirect"
        elif task_type == "RAG":
            return "retrieve_docs"
        else:
            return "react_agent"

    # ========== Redirect 节点 ==========
    def admission_redirect_node(self, state: AgentState) -> dict:
        return {
            "final_answer": (
                "关于招生录取的具体信息（如招生章程、历年分数线、招生计划等），"
                "建议您使用\"山西大学本科招生\"官方小程序或\"山西大学本科招生网\"查询，那里有最权威、最及时的数据。\n\n"
                "同时，如果你还想了解山西大学的校园百科、专业和学科、师资方向、课程安排等信息，我也可以直接帮你解答。"
            ),
            "source": "Redirect"
        }

    # ========== RAG Pipeline 节点 ==========
    def retrieve_docs_node(self, state: AgentState) -> dict:
        """检索文档"""
        question = state["original_question"]
        # 调用混合检索器
        docs = self.retriever.invoke(question)
        # 格式化为统一结构
        retrieved_docs = [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "未知")
            }
            for doc in docs[:3]  # 取前3个
        ]
        return {"retrieved_docs": retrieved_docs}

    def check_relevance_node(self, state: AgentState) -> dict:
        """相关性检查"""
        result = self.relevance_checker.check(
            question=state["original_question"],
            retrieved_docs=state["retrieved_docs"]
        )
        return {
            "is_relevant": result["is_relevant"],
        }

    def after_relevance_check(self, state: AgentState) -> Literal["research", "web_search_fallback"]:
        """相关性检查后的路由"""
        if state["is_relevant"]:
            return "research"
        else:
            return "web_search_fallback"

    def research_node(self, state: AgentState) -> dict:
        """生成答案"""
        # 如果是重新生成，传入上次验证不通过的原因
        validation_reason = state.get("validation_reason", "")

        result = self.researcher.generate(
            question=state["original_question"],
            retrieved_docs=state["retrieved_docs"],
            validation_reason=validation_reason
        )

        generation_count = state.get("generation_count", 0) + 1

        return {
            "generated_answer": result["draft_answer"],
            "generation_count": generation_count
        }

    def verify_node(self, state: AgentState) -> dict:
        """验证答案"""
        result = self.verifier.check(
            answer=state["generated_answer"],
            retrieved_docs=state["retrieved_docs"]
        )
        return {
            "is_valid": result["is_valid"],
            "validation_reason": result["reason"]
        }

    def after_verify(self, state: AgentState) -> Literal["final_output", "research", "web_search_fallback"]:
        """验证后的路由"""
        if state["is_valid"]:
            return "final_output"
        elif state["generation_count"] >= 3:
            return "web_search_fallback"
        else:
            return "research"

    def web_search_fallback_node(self, state: AgentState) -> dict:
        """兜底联网搜索"""
        question = state["original_question"]
        answer = self.web_searcher.search_and_answer(question)
        return {
            "final_answer": answer,
            "source": "Web_Search"
        }

    # ========== ReAct 节点 ==========

    def react_agent_node(self, state: AgentState) -> dict:
        """ReAct Agent：绑定工具，自主决策"""
        return self.react_agent.reason(state)

    def react_tools_node(self, state: AgentState) -> dict:
        """执行 ReAct Agent 的工具调用"""
        return self.react_agent.act(state)

    def should_continue_react(self, state: AgentState) -> Literal["continue", "end"]:
        """ReAct 循环判断"""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"
        else:
            return "end"

    # ========== 统一出口节点 ==========

    def final_output_node(self, state: AgentState) -> dict:
        """
        统一出口节点。
        Redirect / Web_Search 已在各自节点写入 final_answer 和 source，直接透传。
        RAG 验证通过则从 generated_answer 写入。
        ReAct 路径则从 messages 中最后一条 AIMessage 提取答案。
        """
        # 如果已经有 final_answer（来自 Redirect 或 Web_Search Fallback），直接透传
        if state.get("final_answer"):
            return {}

        # 如果 RAG 验证通过，从 generated_answer 写入
        if state.get("is_valid") and state.get("generated_answer"):
            return {
                "final_answer": state["generated_answer"],
                "source": "RAG"
            }

        # 否则是 ReAct 路径：取最后一条 AIMessage 的内容作为答案
        messages = state["messages"]
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                return {
                    "final_answer": msg.content,
                    "source": "ReAct"
                }

        # 兜底：理论上不会到这里
        return {
            "final_answer": "抱歉，我暂时无法回答这个问题。",
            "source": "ReAct"
        }

    # ========== 对外接口 ==========

    def run(self, user_message: str) -> dict:
        """运行 workflow，返回最终状态"""
        initial_state = {
            "messages": [HumanMessage(content=user_message)],
            "task_type": "",
            "original_question": user_message,
            "retrieved_docs": [],
            "is_relevant": False,
            "generated_answer": "",
            "generation_count": 0,
            "is_valid": False,
            "validation_reason": "",
            "final_answer": "",
            "source": ""
        }
        final_state = self.compiled_workflow.invoke(initial_state)
        print("*********")
        print(final_state)
        print("&&&&&&&&")
        return {
            "answer": final_state["final_answer"],
            "source": final_state["source"],
            "task_type": final_state["task_type"]
        }

    def save_workflow_img(self):
        # 直接保存为文件
        png_data = self.compiled_workflow.get_graph().draw_png()
        with open("workflow.png", "wb") as f:
            f.write(png_data)
        print("✅ 工作流图已保存为: workflow.png")
        print("请在项目目录中打开该文件查看")