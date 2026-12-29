"""
覆盖所有路径的测试问题
"""
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
from retriever.build_retriever import RetrieverBuilder

TEST_CASES = [
    # ========== Redirect - 招生报考类 ==========
    {
        "question": "计算机专业去年在河北多少分？",
        "expected_task_type": "Redirect",
        "expected_source": "Redirect",
        "description": "招生分数线查询 → Redirect"
    },
    {
        "question": "580分能上山大吗？",
        "expected_task_type": "Redirect",
        "expected_source": "Redirect",
        "description": "录取可能性 → Redirect"
    },
    {
        "question": "今年的招生章程在哪看？",
        "expected_task_type": "Redirect",
        "expected_source": "Redirect",
        "description": "招生章程 → Redirect"
    },

    # ========== RAG - 校园百科类 → 检索成功 ==========
    {
        "question": "山西大学有几个校区？",
        "expected_task_type": "RAG",
        "expected_source": "RAG",
        "description": "校园基本信息 → RAG 成功"
    },
    {
        "question": "山大的食堂怎么样？",
        "expected_task_type": "RAG",
        "expected_source": "RAG",
        "description": "校园生活 → RAG 成功"
    },

    # ========== RAG - 校园百科类 → 不相关 → Web_Search Fallback ==========
    # 这类问题需要文档库里确实没有相关内容，才能触发 fallback
    # 以下假设文档库不包含这些内容
    {
        "question": "山西大学的校花是什么？",
        "expected_task_type": "RAG",
        "expected_source": "Web_Search",
        "description": "校花信息 → RAG 不相关 → Web_Search"
    },

    # ========== RAG - 验证失败重试 → 最终走 Web_Search ==========
    # 这类需要 Verifier 连续三次判定不合理，实际中较难触发
    # 暂时跳过
    # {
    #     "question": "**********",
    #     "expected_task_type": "RAG",
    #     "expected_source": "Web_Search",  # 文档可能部分相关但生成内容被判定不合理
    #     "description": "细节信息 → 验证可能失败 → 兜底搜索"
    # },

    # ========== ReAct - KG 工具直接回答 ==========
    {
        "question": "哲学是什么等级？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "学科等级 → KG 直接查"
    },
    {
        "question": "张靖教授的研究方向是什么？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "老师研究方向 → KG 直接查 →KG没有 ->联网搜索"
    },
    {
        "question": "计算机科学与技术专业学什么专业课？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "专业课查询 → KG 直接查"
    },
    {
        "question": "算法与数据结构什么时候上课？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "课程时间 → KG 直接查"
    },

    # ========== ReAct - 对比类问题 ==========
    {
        "question": "数据科学与大数据技术和计算机科学与技术的专业课有什么区别？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "专业对比 → KG 多次查询"
    },
    {
        "question": "哲学和物理学哪个等级更高？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "学科对比 → KG 多次查询"
    },

    # ========== ReAct - KG 查不到 → 联网搜索 ==========
    {
        "question": "张靖老师是教授吗？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "KG 无职称数据 → 联网搜索 或 直接联网搜索 也可能不搜" # 每次都不一样
    },
    {
        "question": "计算机学院王江老师怎么样？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "KG 无职称数据 → 联网搜索 或 直接联网搜索"
    },
    # ========== ReAct - 需要额外上下文 → 诚实兜底 ==========
    # todo:没解决呢。
    # 给tool的说明加限制，也没生效，还是调用了。-- 【注意】：该知识图谱存储的是本学期的相关信息，如果问题超出涉及知识图谱范围外的数据（如下学期、往年），请不要调用此工具
    # 可以在system prompt里加约束，但又感觉太限制了，预想路径了。但如果是人的话，看到工具说了是本学期的，可能人就不会查了，当然也有些人不认真，真的会查。
    # 在system prompt里加了Before using any tool, carefully read its description.也不好说
    # 在system prompt里又加了Before calling a tool, confirm that its intended use matches the user's question. If unsure, express your uncertainty in the response rather than calling the tool directly.  也不好使
    # 可能的解决方案：
    # 但是：
    # 为了一个不影响核心功能的边缘问题，让架构变复杂、代码变绕，得不偿失。
    {
        "question": "我今天有什么课？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "缺用户身份 → LLM 诚实告知"
    },
    {
        "question": "下学期有什么专业课？",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "下学期数据 → LLM 诚实告知只有本学期"
    },

    # ========== 边界情况 ==========
    {
        "question": "你好",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "闲聊 → ReAct 直接回答"
    },
    {
        "question": "谢谢你",
        "expected_task_type": "ReAct",
        "expected_source": "ReAct",
        "description": "礼貌用语 → ReAct 直接回答"
    },
]

# ========== 运行测试 ==========
if __name__ == "__main__":
    from workflow import AgentWorkflow
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="deepseek-chat", api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    builder = RetrieverBuilder()
    hybrid_retriever = builder.load_from_disk()

    workflow = AgentWorkflow(llm, hybrid_retriever)

    for i, case in enumerate(TEST_CASES):
        print(f"\n{'=' * 60}")
        print(f"测试 {i + 1}: {case['description']}")
        print(f"问题: {case['question']}")

        result = workflow.run(case["question"])

        print(f"task_type: {result['task_type']} (期望: {case['expected_task_type']})")
        print(f"source:    {result['source']} (期望: {case['expected_source']})")
        print(f"answer:    {result['answer'][:200]}...")

        # 简单断言
        if result["task_type"] == case["expected_task_type"]:
            print("✅ task_type 匹配")
        else:
            print("❌ task_type 不匹配")

        if result["source"] == case["expected_source"]:
            print("✅ source 匹配")
        else:
            print("❌ source 不匹配")

# 山西大学校训是什么？
# 山西大学的校歌怎么唱？
# 山西大学大同校区有哪些学院？