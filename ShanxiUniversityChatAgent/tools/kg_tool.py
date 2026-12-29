from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from py2neo import Graph

from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from utils.llm_factory import create_llm

KG_SCHEMA = """
知识图谱 Schema（山西大学教学科研知识库）

【实体 - 9类】
Subject(name)         # 学科，如"哲学""物理学"
Level(name)           # 学科等级，如"A+""B+""C"
Teacher(name)         # 老师，如"张靖"
Search_Direction(name) # 研究方向，如"量子光学"
Major(name)           # 专业，如"计算机科学与技术"
Major_Detail(name)    # 专业详细介绍
Course(name)          # 课程，专业课和公共课都是此类型
Teacher_Course_Info(name)  # 老师上课信息（含课程名、时间、地点）
Course_Info(name)     # 课程上课信息（含时间、地点、授课老师）

【关系 - 7类】
(Subject)-[:SUBJECT_LEVEL]->(Level)              # 学科等级（支持双向查询）
(Teacher)-[:SEARCH]->(Search_Direction)          # 老师研究方向（支持双向查询）
(Major)-[:DETAIL]->(Major_Detail)                # 专业详细介绍
(Major)-[:MAJOR_IN]->(Course)                    # 专业课
(Major)-[:PUBLIC_IN]->(Course)                   # 公共课
(Teacher)-[:TEACHES]->(Teacher_Course_Info)      # 老师教课信息
(Course)-[:COURSE_INFO]->(Course_Info)           # 课程上课信息

【注意】
- 所有类型名和关系名区分大小写，严格按上述命名
- 专业课用 MAJOR_IN，公共课用 PUBLIC_IN
- 判断某专业是否上某课程时，两关系都要查：[:MAJOR_IN|PUBLIC_IN]

"""


@tool
def query_knowledge_graph(question: str) -> str:
    """
    查询山西大学教学科研知识图谱。该知识图谱存储的是本学期的相关信息。

    可以查询：
    - 学科建设等级（某学科什么等级 / 某等级有哪些学科）
    - 老师研究方向（某老师研究什么 / 某方向有哪些老师）
    - 专业详情、专业课、公共课
    - 老师上课信息、课程上课信息

    当用户询问学术、课程、专业、老师、学科建设等相关问题时使用此工具。
    """
    graph = Graph(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    llm = create_llm()
    schema = KG_SCHEMA
    previous_error = ""
    previous_cypher = ""

    for attempt in range(3):
        cypher = _generate_cypher(llm, question, schema, previous_error, previous_cypher)
        try:
            result = _execute_cypher(graph, cypher)
            return result
        except Exception as e:
            previous_error = str(e)
            previous_cypher = cypher

    return "知识图谱查询失败，已达到最大重试次数，请尝试联网搜索或换个方式提问。"


def _generate_cypher(llm: ChatOpenAI, question: str, schema: str, previous_error: str = "",
                     previous_cypher: str = "") -> str:
    """用 LLM 生成 Cypher 查询语句"""
    error_hint = ""
    if previous_error and previous_cypher:
        error_hint = f"""
        上一次生成的 Cypher 执行失败：
        Cypher 语句：{previous_cypher}
        错误信息：{previous_error}

        请修正错误，重新生成正确的 Cypher 语句。"""

    prompt = f"""
    你是一个 Neo4j Cypher 查询专家。根据以下知识图谱 Schema，将用户问题转化为 Cypher 查询语句。

    {schema}

    {error_hint}

    用户问题：{question}

    【铁律】要求：
    - 只输出 Cypher 查询语句，不要任何其他内容
    - 每次只生成一条 Cypher 查询，不要使用 UNION 或 UNION ALL
    - 严格使用 Schema 中定义的实体名、关系名和属性名，区分大小写
    - 禁止使用 Schema 中未出现的任何实体名、关系名、属性名
    """

    return llm.invoke(prompt).content.strip()


def _execute_cypher(graph: Graph, cypher: str) -> str:
    result = graph.run(cypher)
    records = [dict(record) for record in result]
    if not records:
        return "查询结果为空"
    return str(records)


# def create_kg_tool(llm: ChatOpenAI):
#     """创建 KG 查询工具，注入 LLM 实例"""
#
#     @tool
#     def query_knowledge_graph(question: str) -> str:
#         """
#         查询山西大学教学科研知识图谱。该知识图谱存储的是本学期的相关信息。
#
#         可以查询：
#         - 学科建设等级（某学科什么等级 / 某等级有哪些学科）
#         - 老师研究方向（某老师研究什么 / 某方向有哪些老师）
#         - 专业详情、专业课、公共课
#         - 老师上课信息、课程上课信息
#
#         当用户询问学术、课程、专业、老师、学科建设等相关问题时使用此工具。
#         """
#         # todo
#     return query_knowledge_graph