# api_server.py
import atexit
import os

from flask import Flask, jsonify, request

from qa_system import (
    JointBERTService,
    KnowledgeGraphService,
    MODEL_DIR,
    NEO4J_URI,
    NEO4J_USER,
    NEO4J_PASSWORD,
)

app = Flask(__name__)

nlu_service = JointBERTService(MODEL_DIR)
kg_service = KnowledgeGraphService(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)


@atexit.register
def _shutdown_services():
    kg_service.close()


@app.route("/health", methods=["GET"])
def health():
    status_code = 200 if kg_service.driver else 503
    status_text = "ok" if status_code == 200 else "degraded"
    return jsonify({"status": status_text}), status_code


@app.route("/api/v1/qa", methods=["POST"])
def qa_handler():
    payload = request.get_json(silent=True) or {}
    question = payload.get("question")

    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "question must be a non-empty string"}), 400

    question = question.strip()
    intent, slots = nlu_service.predict(question)

    kg_response = kg_service.query(intent, slots, return_debug=True)
    if not isinstance(kg_response, dict):
        kg_response = {
            "answer": kg_response,
            "records": [],
            "cypher": None,
            "params": {},
        }

    response_body = {
        "intent": intent,
        "slots": slots,
        "answer": kg_response.get("answer"),
        "records": kg_response.get("records", []),
        "cypher": kg_response.get("cypher"),
        "params": kg_response.get("params", {}),
    }

    error_message = kg_response.get("error")
    if error_message:
        response_body["error"] = error_message
        if "数据库未连接" in error_message:
            return jsonify(response_body), 503
        if "查询出错" in error_message or "构建查询语句失败" in error_message:
            return jsonify(response_body), 500
        return jsonify(response_body), 404

    if not response_body["records"]:
        response_body["error"] = "未查询到匹配结果"
        return jsonify(response_body), 404

    return jsonify(response_body), 200


if __name__ == "__main__":
    host = os.getenv("QA_API_HOST", "0.0.0.0")
    port = int(os.getenv("QA_API_PORT", "8000"))
    app.run(host=host, port=port)