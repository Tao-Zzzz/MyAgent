"""Small local web workbench for Gaia Graph."""

from __future__ import annotations

import argparse
import base64
import json
import re
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gaia_graph.agent import answer_question
from gaia_graph.retrieval import retrieve_chunks


PROJECT_ROOT = Path(__file__).absolute().parents[2]
UPLOAD_DIR = PROJECT_ROOT / ".workbench_uploads"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / ".workbench_kbs"
MAX_UPLOAD_BYTES = 2_000_000
MAX_SESSION_TURNS = 6
SESSION_HISTORY: dict[str, list[dict[str, object]]] = {}
EXAMPLE_FILES = {
    "company_handbook.txt": "examples/company_handbook.txt",
    "vendor_scores.csv": "examples/vendor_scores.csv",
    "vendor_policy.txt": "examples/vendor_policy.txt",
    "people.csv": "examples/people.csv",
    "hello.txt": "examples/hello.txt",
    "sample.pdf": "examples/sample.pdf",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gaia_graph.app", description="Run the Gaia Graph local web workbench.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind.")
    return parser


def answer_payload(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Run the agent from a JSON-like request payload."""

    question = str(payload.get("question", "")).strip()
    if not question:
        return HTTPStatus.BAD_REQUEST, {"error": "question is required"}

    knowledge_base = _safe_knowledge_base_name(str(payload.get("knowledge_base") or ""))
    session_id = _safe_session_id(str(payload.get("session_id") or "")) if "session_id" in payload else ""
    use_saved_knowledge_base = bool(payload.get("use_saved_knowledge_base", True))
    try:
        selected_files = _selected_example_files(payload.get("files", []))
        saved_files = _knowledge_base_files(knowledge_base) if use_saved_knowledge_base else []
        uploaded_files = _uploaded_files(payload.get("uploaded_files", []), knowledge_base=knowledge_base)
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    conversation_context = _conversation_context(session_id) if session_id else ""
    agent_question = _contextual_question(_workbench_question(question), conversation_context)
    response = answer_question(
        agent_question,
        files=selected_files + saved_files + uploaded_files,
        workspace=str(PROJECT_ROOT),
        real_search=bool(payload.get("real_search", False)),
        hybrid_retrieval=bool(payload.get("hybrid_retrieval", False)),
        trace=bool(payload.get("trace", True)),
        output=str(payload.get("output", "concise")),
    )
    source_refs = _source_refs(response.parsed_files, response.question)
    if session_id:
        _remember_turn(
            session_id,
            question=question,
            agent_question=response.question,
            answer=response.answer_object.value,
            source_refs=source_refs,
        )
    return HTTPStatus.OK, {
        "question": question,
        "agent_question": response.question,
        "session_id": session_id,
        "conversation_context": conversation_context,
        "conversation": _session_public_history(session_id) if session_id else [],
        "knowledge_base": knowledge_base,
        "answer": response.answer,
        "answer_object": response.answer_object.to_dict(),
        "verification": response.verification,
        "verification_diagnostics": response.verification_diagnostics,
        "logs": response.logs,
        "evidence": [asdict(item) for item in response.evidence],
        "grounding": [item.to_dict() for item in response.grounding],
        "parsed_files": [asdict(item) for item in response.parsed_files],
        "source_refs": source_refs,
        "trace": [asdict(item) for item in response.trace],
    }


def _selected_example_files(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    files: list[str] = []
    for value in values:
        path = EXAMPLE_FILES.get(str(value))
        if path:
            files.append(path)
    return files


def _uploaded_files(values: Any, *, knowledge_base: str = "") -> list[str]:
    if not isinstance(values, list):
        return []

    target_dir = _knowledge_base_dir(knowledge_base) if knowledge_base else UPLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for index, item in enumerate(values, start=1):
        if not isinstance(item, dict):
            continue
        name = _safe_upload_name(str(item.get("name") or f"upload-{index}.txt"))
        if not name.lower().endswith((".txt", ".csv", ".pdf")):
            raise ValueError(f"unsupported upload type: {name}")
        encoded = str(item.get("content") or "")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError(f"invalid upload content: {name}") from exc
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(f"upload is too large: {name}")
        target = _unique_upload_path(target_dir, name)
        target.write_bytes(content)
        files.append(str(target.relative_to(PROJECT_ROOT)))
    return files


def _safe_upload_name(value: str) -> str:
    name = Path(value).name.strip() or "upload.txt"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _safe_knowledge_base_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._-")[:64]


def _safe_session_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._-")[:80] or "default"


def _knowledge_base_dir(name: str) -> Path:
    return KNOWLEDGE_BASE_DIR / name


def _knowledge_base_files(name: str) -> list[str]:
    if not name:
        return []
    root = _knowledge_base_dir(name)
    if not root.is_dir():
        return []
    return [
        str(path.relative_to(PROJECT_ROOT))
        for path in sorted(root.iterdir())
        if path.is_file() and path.suffix.lower() in {".txt", ".csv", ".pdf"}
    ]


def _unique_upload_path(root: Path, name: str) -> Path:
    candidate = root / name
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    for index in range(2, 1000):
        numbered = root / f"{stem}-{index}{suffix}"
        if not numbered.exists():
            return numbered
    raise ValueError(f"too many uploaded files named: {name}")


def _source_refs(parsed_files: list[Any], question: str) -> list[dict[str, object]]:
    refs: list[dict[str, object]] = []
    chunk_refs = _chunk_refs_by_path(parsed_files, question)
    for index, item in enumerate(parsed_files, start=1):
        path = Path(item.path)
        refs.append(
            {
                "id": f"file-{index}",
                "name": path.name,
                "path": item.path,
                "file_type": item.file_type,
                "summary": item.summary,
                "chunks": chunk_refs.get(item.path, []),
            }
        )
    return refs


def _chunk_refs_by_path(parsed_files: list[Any], question: str) -> dict[str, list[dict[str, object]]]:
    hits = retrieve_chunks(question, parsed_files, limit=6)
    refs: dict[str, list[dict[str, object]]] = {}
    for hit in hits:
        refs.setdefault(hit.chunk.source_path, []).append(
            {
                "id": hit.ref,
                "score": round(hit.score, 4),
                "text": hit.chunk.text,
                "matched_terms": list(hit.matched_terms),
            }
        )
    return refs


def _conversation_context(session_id: str) -> str:
    turns = SESSION_HISTORY.get(session_id, [])[-3:]
    if not turns:
        return ""
    lines = ["Previous conversation context:"]
    for index, turn in enumerate(turns, start=1):
        lines.append(f"{index}. User asked: {turn['question']}")
        lines.append(f"   Answer: {_context_answer(str(turn['answer']))}")
    return "\n".join(lines)


def _context_answer(answer: str) -> str:
    without_source = re.sub(r"\s*\[Source:[^\]]+\]", "", answer)
    without_supporting = without_source.split(". Supporting snippets:", 1)[0]
    return without_supporting[:500]


def _contextual_question(question: str, context: str) -> str:
    if not context or not _looks_like_followup(question):
        return question
    return f"{context}\nFollow-up question: {question}"


def _looks_like_followup(question: str) -> bool:
    lowered = question.lower().strip()
    if len(lowered) <= 24:
        return True
    followup_markers = (
        "那",
        "这个",
        "它",
        "其",
        "上述",
        "前面",
        "刚才",
        "超过",
        "如果",
        "then",
        "that",
        "it",
        "above",
    )
    return any(marker in lowered for marker in followup_markers)


def _remember_turn(
    session_id: str,
    *,
    question: str,
    agent_question: str,
    answer: str,
    source_refs: list[dict[str, object]],
) -> None:
    turns = SESSION_HISTORY.setdefault(session_id, [])
    turns.append(
        {
            "question": question,
            "agent_question": agent_question,
            "answer": answer,
            "source_refs": source_refs,
        }
    )
    del turns[:-MAX_SESSION_TURNS]


def _session_public_history(session_id: str) -> list[dict[str, object]]:
    return [
        {
            "question": str(turn["question"]),
            "answer": str(turn["answer"]),
            "source_refs": turn.get("source_refs", []),
        }
        for turn in SESSION_HISTORY.get(session_id, [])
    ]


def _workbench_question(question: str) -> str:
    """Map stable Chinese demo prompts onto deterministic agent capabilities."""

    normalized = "".join(question.lower().split())
    prompt_map = {
        "差旅报销需要在多久内提交？": "差旅报销需要在多久内提交？",
        "差旅报销需要在多久内提交": "差旅报销需要在多久内提交？",
        "远程办公每周最多几天？": "远程办公每周最多几天？",
        "远程办公每周最多几天": "远程办公每周最多几天？",
        "敏感资料可以上传到外部网盘吗？": "敏感资料可以上传到外部网盘吗？",
        "敏感资料可以上传到外部网盘吗": "敏感资料可以上传到外部网盘吗？",
        "采购超过10万元需要几家供应商？": "采购超过10万元需要几家供应商？",
        "采购超过10万元需要几家供应商": "采购超过10万元需要几家供应商？",
        "根据准入政策，推荐哪家供应商？": "Using the policy, which vendor should we recommend?",
        "根据准入政策推荐哪家供应商": "Using the policy, which vendor should we recommend?",
        "总分最高的供应商是谁？": "Which vendor has the highest total score?",
        "总分最高的供应商是谁": "Which vendor has the highest total score?",
        "平均总分是多少？": "What is the average total score?",
        "平均总分是多少": "What is the average total score?",
        "pdf里的答案是什么？": "What answer is in the attached PDF?",
        "pdf里的答案是什么": "What answer is in the attached PDF?",
        "汇总这份csv": "Summarize the attached CSV",
    }
    return prompt_map.get(normalized, question)


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "GaiaGraphWorkbench/0.1"

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._write_html(INDEX_HTML)
            return
        self._write_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/api/answer":
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            status, response = answer_payload(payload)
            self._write_json(status, response)
        except Exception as exc:
            self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _write_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Gaia Graph workbench running at {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>可配置企业知识库 Agent</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f3f5f8;
      --panel: #ffffff;
      --text: #172033;
      --muted: #667085;
      --line: #d6dce6;
      --soft: #eef2f6;
      --accent: #0e7490;
      --accent-strong: #155e75;
      --ok: #0f7a55;
      --warn: #b45309;
      --code: #111827;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 18px 28px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .brand { display: grid; gap: 4px; }
    h1 { margin: 0; font-size: 22px; font-weight: 700; }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .subtitle { color: var(--muted); font-size: 13px; }
    .status {
      color: var(--accent-strong);
      background: #e6f3f6;
      border: 1px solid #b9dce5;
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 13px;
      white-space: nowrap;
    }
    main {
      display: grid;
      grid-template-columns: minmax(330px, 440px) minmax(0, 1fr);
      gap: 18px;
      padding: 18px;
      max-width: 1380px;
      margin: 0 auto;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    .panel-title {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }
    label {
      display: block;
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    textarea, input[type="text"] {
      width: 100%;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 11px 12px;
      font: inherit;
      line-height: 1.55;
    }
    textarea {
      min-height: 120px;
    }
    textarea:focus, input[type="text"]:focus {
      outline: 2px solid #b9dce5;
      border-color: var(--accent);
    }
    .quick-actions, .examples, .toggles, .uploads {
      display: grid;
      gap: 8px;
      margin: 14px 0;
    }
    .row {
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 14px;
    }
    .material {
      justify-content: space-between;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      background: #fbfcfd;
    }
    .material input { margin: 0; }
    .badge {
      color: var(--muted);
      background: var(--soft);
      border-radius: 999px;
      padding: 2px 8px;
      font-size: 12px;
      white-space: nowrap;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    button {
      border: 1px solid var(--accent);
      background: var(--accent);
      color: white;
      border-radius: 6px;
      padding: 9px 13px;
      font-weight: 700;
      cursor: pointer;
      min-height: 38px;
    }
    button.secondary {
      color: var(--accent-strong);
      background: white;
    }
    button.ghost {
      color: var(--text);
      border-color: var(--line);
      background: #fbfcfd;
      text-align: left;
      font-weight: 600;
    }
    button:disabled { opacity: 0.55; cursor: wait; }
    input[type="file"] {
      width: 100%;
      border: 1px dashed var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fbfcfd;
    }
    .kpis {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
    }
    .kpi-value {
      font-size: 22px;
      font-weight: 800;
      line-height: 1.2;
    }
    .kpi-label {
      color: var(--muted);
      font-size: 12px;
      margin-top: 4px;
    }
    .result-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    .summary-card {
      grid-column: 1 / -1;
      display: grid;
      grid-template-columns: minmax(0, 1.15fr) minmax(260px, 0.85fr);
      gap: 16px;
    }
    .answer {
      font-size: 28px;
      font-weight: 700;
      margin: 4px 0 12px;
      overflow-wrap: anywhere;
    }
    .decision {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      color: var(--ok);
      background: #eaf7f1;
      border: 1px solid #bfe5d3;
      border-radius: 999px;
      padding: 5px 9px;
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .meta {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .explain {
      border-left: 3px solid var(--accent);
      padding-left: 12px;
      color: #344054;
      font-size: 14px;
      line-height: 1.65;
      white-space: pre-wrap;
    }
    pre {
      margin: 0;
      max-height: 360px;
      overflow: auto;
      background: var(--code);
      color: #e5e7eb;
      border-radius: 6px;
      padding: 12px;
      font-size: 12px;
      line-height: 1.45;
    }
    .list {
      display: grid;
      gap: 8px;
      font-size: 13px;
    }
    .item {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px;
      background: #fbfcfd;
      line-height: 1.55;
    }
    .error { color: var(--warn); font-weight: 700; }
    @media (max-width: 860px) {
      main, .result-grid, .summary-card, .kpis { grid-template-columns: 1fr; }
      header { align-items: flex-start; flex-direction: column; }
      .status { white-space: normal; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>可配置企业知识库 Agent</h1>
      <div class="subtitle">上传不同文件，即可切换成对应业务知识库的问答 Agent</div>
    </div>
    <div class="status">LangGraph · 文件解析 · 工具路由 · 验证闭环</div>
  </header>
  <main>
    <section>
      <div class="panel-title">
        <h2>知识库配置</h2>
        <span class="badge">TXT / CSV / PDF</span>
      </div>
      <label for="question">你的问题</label>
      <textarea id="question">差旅报销需要在多久内提交？</textarea>
      <div class="uploads">
        <label for="knowledgeBase">知识库名称</label>
        <input id="knowledgeBase" type="text" value="company-demo" placeholder="例如 hr-policy 或 support-demo">
        <div class="meta">填写名称后，上传文件会保存到这个知识库，后续可继续复用。</div>
      </div>
      <div class="quick-actions">
        <label>常用问题</label>
        <button class="ghost quick" data-question="差旅报销需要在多久内提交？" data-files="company_handbook.txt">报销时限</button>
        <button class="ghost quick" data-question="远程办公每周最多几天？" data-files="company_handbook.txt">远程办公</button>
        <button class="ghost quick" data-question="敏感资料可以上传到外部网盘吗？" data-files="company_handbook.txt">信息安全</button>
        <button class="ghost quick" data-question="采购超过10万元需要几家供应商？" data-files="company_handbook.txt">采购制度</button>
      </div>
      <div class="examples">
        <label>内置知识库样例</label>
        <label class="row material"><span><input type="checkbox" value="company_handbook.txt" checked> 企业制度手册</span><span class="badge">TXT</span></label>
        <label class="row material"><span><input type="checkbox" value="vendor_scores.csv"> 供应商评分表</span><span class="badge">CSV</span></label>
        <label class="row material"><span><input type="checkbox" value="vendor_policy.txt"> 供应商准入政策</span><span class="badge">TXT</span></label>
        <label class="row material"><span><input type="checkbox" value="sample.pdf"> PDF 样例材料</span><span class="badge">PDF</span></label>
      </div>
      <div class="uploads">
        <label for="upload">上传你的知识库文件</label>
        <input id="upload" type="file" multiple accept=".txt,.csv,.pdf">
        <div id="uploadList" class="meta">未选择文件。上传文件只用于本地本次演示。</div>
      </div>
      <div class="toggles">
        <label class="row"><input id="trace" type="checkbox" checked> 记录执行轨迹</label>
        <label class="row"><input id="realSearch" type="checkbox"> 启用实时网页检索</label>
      </div>
      <div class="actions">
        <button id="ask">查询知识库</button>
        <button class="secondary" id="resetDemo">恢复演示</button>
      </div>
      <p class="meta">面试展示时可以先用内置制度手册，再上传一份新 TXT/CSV/PDF，说明这个 Agent 是可配置的。</p>
    </section>
    <div>
      <div class="kpis">
        <div class="kpi"><div class="kpi-value" id="fileKpi">1</div><div class="kpi-label">已选知识文件</div></div>
        <div class="kpi"><div class="kpi-value">本地</div><div class="kpi-label">默认运行模式</div></div>
        <div class="kpi"><div class="kpi-value" id="verifyKpi">待查询</div><div class="kpi-label">验证状态</div></div>
      </div>
      <div class="result-grid">
        <section class="summary-card">
          <div>
            <div class="decision" id="decisionBadge">等待查询</div>
            <h2>答案</h2>
            <div id="answer" class="answer">-</div>
            <div id="meta" class="meta"></div>
          </div>
          <div>
            <h2>依据摘要</h2>
            <div id="explain" class="explain">提交问题后展示命中的文件片段、置信度和验证结果。</div>
          </div>
        </section>
        <section>
          <h2>证据记录</h2>
          <div id="evidence" class="list"></div>
        </section>
        <section>
          <h2>文件解析</h2>
          <div id="files" class="list"></div>
        </section>
        <section>
          <h2>执行轨迹</h2>
          <pre id="traceBox">[]</pre>
        </section>
        <section>
          <h2>节点日志</h2>
          <div id="logs" class="list"></div>
        </section>
        <section>
          <h2>多轮上下文</h2>
          <div id="conversation" class="list"></div>
        </section>
      </div>
    </div>
  </main>
  <script>
    const question = document.getElementById('question');
    const ask = document.getElementById('ask');
    const answer = document.getElementById('answer');
    const meta = document.getElementById('meta');
    const explain = document.getElementById('explain');
    const evidence = document.getElementById('evidence');
    const diagnostics = document.createElement('div');
    diagnostics.id = 'diagnostics';
    diagnostics.className = 'list';
    const diagnosticsSection = document.createElement('section');
    const diagnosticsTitle = document.createElement('h2');
    diagnosticsTitle.textContent = 'Verifier Diagnostics';
    diagnosticsSection.appendChild(diagnosticsTitle);
    diagnosticsSection.appendChild(diagnostics);
    evidence.parentElement.insertAdjacentElement('afterend', diagnosticsSection);
    const files = document.getElementById('files');
    const traceBox = document.getElementById('traceBox');
    const logs = document.getElementById('logs');
    const conversation = document.getElementById('conversation');
    const verifyKpi = document.getElementById('verifyKpi');
    const fileKpi = document.getElementById('fileKpi');
    const decisionBadge = document.getElementById('decisionBadge');
    const upload = document.getElementById('upload');
    const uploadList = document.getElementById('uploadList');
    const knowledgeBase = document.getElementById('knowledgeBase');
    const sessionId = 'session-' + Math.random().toString(36).slice(2);

    document.querySelectorAll('.quick').forEach(button => {
      button.onclick = () => {
        question.value = button.dataset.question;
        setFiles(button.dataset.files.split(',').filter(Boolean));
      };
    });
    document.getElementById('resetDemo').onclick = () => {
      question.value = '差旅报销需要在多久内提交？';
      setFiles(['company_handbook.txt']);
      upload.value = '';
      renderUploadList();
    };
    upload.onchange = renderUploadList;
    ask.onclick = run;
    renderUploadList();
    run();

    function setFiles(names) {
      document.querySelectorAll('.examples input').forEach(input => {
        input.checked = names.includes(input.value);
      });
      updateFileKpi();
    }

    function selectedFiles() {
      return [...document.querySelectorAll('.examples input:checked')].map(input => input.value);
    }

    function renderUploadList() {
      const names = [...upload.files].map(file => file.name);
      uploadList.textContent = names.length ? names.join('、') : '未选择文件。上传文件只用于本地本次演示。';
      updateFileKpi();
    }

    function updateFileKpi() {
      fileKpi.textContent = String(selectedFiles().length + upload.files.length);
    }

    async function run() {
      ask.disabled = true;
      ask.textContent = '查询中...';
      answer.textContent = '检索中...';
      meta.textContent = '';
      explain.textContent = '正在解析文件、执行工具并验证答案。';
      evidence.innerHTML = '';
      diagnostics.innerHTML = '';
      files.innerHTML = '';
      logs.innerHTML = '';
      conversation.innerHTML = '';
      traceBox.textContent = '[]';
      verifyKpi.textContent = '运行中';
      decisionBadge.textContent = '正在查询';
      try {
        const response = await fetch('/api/answer', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            question: question.value,
            session_id: sessionId,
            knowledge_base: knowledgeBase.value,
            use_saved_knowledge_base: true,
            files: selectedFiles(),
            uploaded_files: await readUploads(),
            trace: document.getElementById('trace').checked,
            real_search: document.getElementById('realSearch').checked
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || 'request failed');
        render(data);
      } catch (error) {
        answer.innerHTML = '<span class="error">' + escapeHtml(error.message) + '</span>';
        explain.textContent = '请求失败，请检查问题、文件类型或本地服务日志。';
        verifyKpi.textContent = '失败';
        decisionBadge.textContent = '异常';
      } finally {
        ask.disabled = false;
        ask.textContent = '查询知识库';
      }
    }

    async function readUploads() {
      return Promise.all([...upload.files].map(file => new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const value = String(reader.result || '');
          resolve({name: file.name, content: value.split(',').pop() || ''});
        };
        reader.onerror = () => reject(reader.error || new Error('file read failed'));
        reader.readAsDataURL(file);
      })));
    }

    function render(data) {
      answer.textContent = data.answer_object.value || data.answer;
      const passed = Boolean(data.verification.passed);
      verifyKpi.textContent = passed ? '通过' : '未通过';
      decisionBadge.textContent = passed ? '验证通过' : '需要复核';
      meta.textContent = '置信度 ' + data.answer_object.confidence + ' | 知识库：' + (data.knowledge_base || '临时') + ' | Agent 问题：' + data.agent_question;
      explain.textContent = data.answer_object.explanation || data.answer || '无解释';
      evidence.innerHTML = renderList(
        data.evidence,
        item => '<strong>' + escapeHtml(item.title || '证据') + '</strong><br>' + escapeHtml(item.snippet || '') + '<br><span class="meta">' + escapeHtml(item.url || item.source_id || '') + '</span>',
        '暂无外部证据；本次结论来自本地知识库文件。'
      );
      diagnostics.innerHTML = renderList(
        data.verification_diagnostics || [],
        item => '<strong>' + escapeHtml(item.code || 'diagnostic') + '</strong><br><span class="meta">' + escapeHtml(item.severity || '') + ' | ' + escapeHtml(item.category || '') + '</span><br>' + escapeHtml(item.message || '') + '<br><span class="meta">Suggested action: ' + escapeHtml(item.suggested_action || '') + '</span>',
        'No verifier diagnostics for this run.'
      );
      files.innerHTML = renderList(
        data.parsed_files,
        item => '<strong>' + fileTypeName(item.file_type) + '</strong><br>' + escapeHtml(item.summary) + '<br><span class="meta">' + escapeHtml(item.path) + '</span>' + sourceRefText(data.source_refs, item.path),
        '未解析任何文件。'
      );
      logs.innerHTML = renderList(data.logs || [], item => escapeHtml(item), '暂无日志。');
      conversation.innerHTML = renderList(
        data.conversation || [],
        item => '<strong>问：</strong>' + escapeHtml(item.question) + '<br><strong>答：</strong>' + escapeHtml(item.answer),
        '暂无上下文。'
      );
      traceBox.textContent = JSON.stringify(data.trace || [], null, 2);
    }

    function renderList(items, renderer, emptyText) {
      if (!items.length) return '<div class="meta">' + escapeHtml(emptyText) + '</div>';
      return items.map(item => '<div class="item">' + renderer(item) + '</div>').join('');
    }

    function fileTypeName(value) {
      const names = {csv: '结构化表格', txt: '文本知识库', pdf: 'PDF 文档'};
      return names[value] || escapeHtml(value);
    }

    function sourceRefText(refs, path) {
      const ref = (refs || []).find(item => item.path === path);
      if (!ref) return '';
      const chunks = (ref.chunks || []).map(chunk =>
        '<br><span class="meta">' + escapeHtml(chunk.id) + ' · score ' + escapeHtml(chunk.score) + '</span>'
      ).join('');
      return '<br><span class="meta">文件引用：' + escapeHtml(ref.id) + '</span>' + chunks;
    }

    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
    }
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
