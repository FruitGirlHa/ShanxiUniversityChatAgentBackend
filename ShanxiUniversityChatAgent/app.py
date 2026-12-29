from flask import Flask, request, jsonify
from flask_cors import CORS

from utils.llm_factory import create_llm
from workflow import AgentWorkflow
from retriever.build_retriever import RetrieverBuilder

app = Flask(__name__)
CORS(app)
# 初始化（应用启动时执行一次）
llm = create_llm()
builder = RetrieverBuilder()
hybrid_retriever = builder.load_from_disk()
workflow = AgentWorkflow(llm, hybrid_retriever)


@app.route("/answer", methods=["POST"])
def answer():
    try:
        data = request.get_json()
        if not data or not data.get("msg"):
            return jsonify({"answer": "没有收到您的问题，请重新输入。", "source": "error", "task_type": ""})

        input_sentence = data.get("msg")
        print(input_sentence)
        print("&&&&")
        result = workflow.run(input_sentence)
        print("******")
        return jsonify({
            "answer": result["answer"],
            "source": result["source"],
            "task_type": result["task_type"]
        })
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return jsonify({
            "answer": "抱歉，系统出现了一些问题，请稍后再试。",
            "source": "error"
        })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
