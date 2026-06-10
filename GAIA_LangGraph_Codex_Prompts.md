# GaiaGraph: 用 LangGraph 循序渐进构建 GAIA Agent 的 Codex 提示词路线图

目标：通过多轮 Codex 任务，逐步生成一个能解决 GAIA 类复杂问题的智能体项目。每一阶段都要求 Codex 先读现状、再实现、再验证，并且你可以跟着代码学习 LangGraph 的状态图、工具调用、验证循环和评测体系。

建议项目目录：`gaia_graph/`

建议技术栈：
- Python 3.11+
- LangGraph
- LangChain / langchain-openai
- Pydantic
- pytest
- python-dotenv
- rich
- httpx / requests
- beautifulsoup4
- pandas

使用方式：每次复制一个阶段的提示词给 Codex。等它完成后，先运行它给出的验证命令，再读这一阶段的核心文件。确认理解后再进入下一阶段。

---

## 阶段 0：创建最小项目骨架

学习目标：
- 了解一个 Agent 项目应该如何组织目录。
- 先建立可运行、可测试、可扩展的基础，而不是一开始写复杂智能体。

复制给 Codex 的提示词：

```text
请在当前仓库下新建一个独立 Python 子项目 `gaia_graph/`，用于实现一个基于 LangGraph 的 GAIA 类解题 Agent。

要求：
1. 不要修改现有 C++/OpenCV 工程文件。
2. 创建清晰的 Python 项目结构：
   - `gaia_graph/src/gaia_graph/`
   - `gaia_graph/tests/`
   - `gaia_graph/examples/`
   - `gaia_graph/README.md`
   - `gaia_graph/.env.example`
   - `gaia_graph/pyproject.toml`
3. 使用 `pyproject.toml` 管理依赖，先加入最小依赖：langgraph、langchain、langchain-openai、pydantic、python-dotenv、pytest、rich。
4. 添加一个最小 CLI：`python -m gaia_graph "问题文本"`，现在可以只返回占位答案。
5. 添加最小单元测试，证明 CLI 或核心函数可运行。
6. 最后运行测试，并在最终回复中说明：
   - 创建了哪些文件
   - 如何安装依赖
   - 如何运行示例
   - 测试结果

实现时请保持代码简洁，避免过度抽象。
```

验收标准：
- `gaia_graph/` 是独立项目。
- `pytest` 能跑通。
- `python -m gaia_graph "hello"` 有输出。

建议重点阅读：
- `pyproject.toml`
- `src/gaia_graph/__main__.py`
- `tests/`

---

## 阶段 1：实现最小 LangGraph 状态图

学习目标：
- 理解 LangGraph 的核心：State、Node、Edge、Graph compile。
- 先做一个无工具、无搜索的最小 Agent 流程。

复制给 Codex 的提示词：

```text
请在 `gaia_graph/` 项目中实现第一个最小 LangGraph Agent。

功能目标：
输入一个问题，经过以下节点：
1. `planner`：生成简短解题计划
2. `solver`：基于计划生成候选答案
3. `formatter`：输出最终答案对象

要求：
1. 定义一个明确的 AgentState，至少包含：
   - question
   - plan
   - draft_answer
   - final_answer
   - logs
2. 每个节点放在独立函数中，命名清晰。
3. 先允许使用 mock LLM 或简单规则，保证没有 API key 也能测试。
4. CLI 调用这个 LangGraph 流程。
5. 添加测试，验证：
   - graph 可以 compile
   - 每个节点会更新对应 state 字段
   - CLI 能输出 final_answer
6. 更新 README，解释 LangGraph 的 State/Node/Edge 在本项目中分别对应什么。

最后运行测试，并报告验证结果。
```

验收标准：
- 有一个真正的 LangGraph 图。
- 不依赖真实 LLM 也能运行测试。
- 你能指出每个节点修改了 State 的哪部分。

建议重点阅读：
- `src/gaia_graph/state.py`
- `src/gaia_graph/graph.py`
- `src/gaia_graph/nodes/`

---

## 阶段 2：接入真实 LLM，但保留 Mock 模式

学习目标：
- 学会把 LLM 调用和业务图逻辑隔离。
- 理解为什么 Agent 系统需要 mockable 的模型接口。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加真实 LLM 接入，同时保留 mock 模式，方便测试。

要求：
1. 新增一个模型客户端抽象，例如 `ModelClient`。
2. 提供两个实现：
   - `MockModelClient`：测试和无 key 环境使用
   - `OpenAIModelClient`：从 `.env` 读取配置，调用 OpenAI 兼容接口
3. planner 和 solver 节点通过 ModelClient 调用模型，不要在节点里直接写 SDK 细节。
4. CLI 支持参数：
   - `--mock` 使用 mock 模型
   - `--model` 指定模型名
5. 测试默认使用 mock，不要求真实 API key。
6. README 补充 `.env` 配置方法和 mock/真实模式区别。

注意：
- 不要让测试依赖外部网络。
- 不要把 API key 写入代码或 README。
- 如果当前依赖版本需要查官方文档，请优先查官方文档。

最后运行测试，并报告验证结果。
```

验收标准：
- `--mock` 可稳定运行。
- 真实模型配置集中在一处。
- 节点逻辑不直接依赖具体 SDK。

建议重点阅读：
- `src/gaia_graph/models.py`
- `src/gaia_graph/config.py`

---

## 阶段 3：加入工具系统和工具路由

学习目标：
- 理解 GAIA Agent 的核心不是“只问 LLM”，而是会选择工具。
- 实现 Tool Router 节点。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加一个最小工具系统和工具路由节点。

功能目标：
Agent 可以根据问题判断是否需要工具，并调用本地工具得到观察结果。

先实现这些工具：
1. `calculator`：安全计算简单数学表达式
2. `date_tool`：处理简单日期差、年份差、星期几
3. `text_search`：在给定文本中查找关键词

图流程调整为：
`planner -> tool_router -> tool_executor -> solver -> verifier -> formatter`

要求：
1. 定义 ToolCall 和 ToolResult 数据结构。
2. AgentState 增加：
   - tool_calls
   - tool_results
   - verification
3. tool_router 先用规则或 mock 模型判断要调用哪些工具。
4. tool_executor 统一执行工具，并捕获错误。
5. verifier 节点检查答案是否利用了必要工具结果。
6. 添加测试覆盖：
   - 数学问题会调用 calculator
   - 日期问题会调用 date_tool
   - 工具错误不会导致程序崩溃
7. README 增加工具系统说明。

最后运行测试，并报告验证结果。
```

验收标准：
- 工具调用是结构化的，不是散落在 prompt 文本里。
- 工具错误会进入 state，而不是直接崩溃。
- verifier 已经存在，哪怕还很简单。

建议重点阅读：
- `src/gaia_graph/tools/`
- `src/gaia_graph/nodes/tool_router.py`
- `src/gaia_graph/nodes/tool_executor.py`

---

## 阶段 4：加入网页检索和证据记录

学习目标：
- GAIA 很多题需要网页证据。
- 学会把“来源、片段、URL、时间”作为一等数据保存。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加网页检索和证据记录能力。

要求：
1. 新增 Evidence 数据结构，至少包含：
   - source_type
   - url 或 source_id
   - title
   - snippet
   - retrieved_at
2. 新增工具：
   - `web_search`：可以先做成接口抽象，默认 mock；如果没有搜索 API key，也要能测试
   - `web_fetch`：抓取 URL 的 HTML 文本，提取标题和正文片段
3. AgentState 增加 `evidence` 字段。
4. researcher 节点负责把 web 工具结果转成 Evidence。
5. verifier 节点检查：
   - final_answer 是否有 evidence 支撑
   - evidence 是否为空
   - 来源是否包含 URL 或 source_id
6. 测试必须使用 mock web_search，不依赖真实互联网。
7. CLI 增加 `--show-evidence`，输出答案时可以显示证据摘要。
8. README 增加“证据优先”的设计说明。

最后运行测试，并报告验证结果。
```

验收标准：
- 答案和证据分开存储。
- mock 搜索可以稳定测试。
- CLI 能显示证据。

建议重点阅读：
- `src/gaia_graph/evidence.py`
- `src/gaia_graph/tools/web.py`
- `src/gaia_graph/nodes/researcher.py`

---

## 阶段 5：加入文件解析能力：CSV、TXT、PDF 占位接口

学习目标：
- GAIA 经常要求读附件。
- 先建立统一文件接口，再逐步增强解析能力。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加文件解析能力，优先支持 TXT 和 CSV，PDF 可以先做接口占位或轻量实现。

要求：
1. 新增工具：
   - `read_text_file`
   - `read_csv_file`
   - `summarize_table`
   - `pdf_extract_text`，如果不加新依赖，可以先返回清晰的 NotImplemented ToolResult
2. 所有文件路径必须限制在用户显式传入的 workspace 或 examples 目录下，避免任意读文件。
3. CLI 支持：
   - `--file path`
   - 可传多个文件
4. AgentState 增加 `attachments` 和 `parsed_files`。
5. planner 或 tool_router 能根据附件类型选择文件工具。
6. 添加 examples：
   - 一个 CSV 示例
   - 一个 TXT 示例
7. 添加测试：
   - 能读取 TXT
   - 能读取 CSV 并统计行列
   - 非法路径会被拒绝
8. README 增加附件处理说明。

最后运行测试，并报告验证结果。
```

验收标准：
- 文件工具有安全边界。
- TXT/CSV 可用。
- PDF 即使未完整实现，也有明确接口和测试覆盖当前行为。

建议重点阅读：
- `src/gaia_graph/tools/files.py`
- `src/gaia_graph/attachments.py`

---

## 阶段 6：实现验证循环和条件边

学习目标：
- LangGraph 的价值在于可控循环，而不是线性链。
- 让 Agent 在答案不可靠时自动回到 research 或 tool 阶段。

复制给 Codex 的提示词：

```text
请把 `gaia_graph/` 的 LangGraph 从线性流程升级为带条件边的验证循环。

目标流程：
1. planner
2. tool_router
3. tool_executor
4. researcher
5. solver
6. verifier
7. 如果 verifier 通过 -> formatter
8. 如果 verifier 不通过且未超过最大轮数 -> 回到 tool_router 或 researcher
9. 如果超过最大轮数 -> formatter 输出带失败原因的答案

要求：
1. AgentState 增加：
   - iteration
   - max_iterations
   - verifier_passed
   - failure_reasons
2. 使用 LangGraph 条件边实现循环，不要在一个节点里写大 while 循环。
3. verifier 至少检查：
   - 是否有 final/draft answer
   - 是否有必要证据
   - 是否存在工具错误
   - 是否达到最大轮数
4. CLI 支持 `--max-iterations`。
5. 添加测试：
   - verifier 失败时会循环
   - 达到最大轮数后会停止
   - verifier 通过时会进入 formatter
6. README 用 Mermaid 或文字图说明新的 graph。

最后运行测试，并报告验证结果。
```

验收标准：
- 真的使用 LangGraph conditional edges。
- 循环次数可控。
- 失败答案会说明失败原因。

建议重点阅读：
- `src/gaia_graph/graph.py`
- `src/gaia_graph/nodes/verifier.py`

---

## 阶段 7：建立 GAIA 风格本地评测集

学习目标：
- Agent 工程必须可评测。
- 不追求一次做强，而是能持续发现失败类型。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加一个 GAIA 风格的本地评测系统。

要求：
1. 新增 `evals/` 目录，包含一个小型 JSONL 评测集。
2. 每条样本包含：
   - id
   - question
   - expected_answer
   - category
   - attachments
   - notes
3. 先创建 8-12 条自造样本，覆盖：
   - 简单数学
   - 日期推理
   - 文本查找
   - CSV 统计
   - 需要 mock web evidence 的问题
4. 新增评测命令：
   - `python -m gaia_graph.eval evals/mini_gaia.jsonl --mock`
5. 评测输出：
   - accuracy
   - 每题是否正确
   - 实际答案
   - 失败原因
   - 工具调用次数
6. exact match 先用规范化字符串比较：
   - trim
   - lower
   - 去除多余空格
7. 添加测试覆盖评测逻辑。
8. README 增加评测使用方法。

最后运行测试和一次 mock eval，并报告结果。
```

验收标准：
- 有本地 mini eval。
- 每次改 Agent 后可以量化是否变好。
- 失败原因可见。

建议重点阅读：
- `src/gaia_graph/eval.py`
- `evals/mini_gaia.jsonl`

---

## 阶段 8：加入执行轨迹和可观测性

学习目标：
- 学会调试 Agent。
- 让每个节点做了什么、为什么失败都能复盘。

复制给 Codex 的提示词：

```text
请给 `gaia_graph/` 增加执行轨迹和可观测性能力。

要求：
1. 定义 TraceEvent 数据结构，至少包含：
   - node
   - event_type
   - message
   - timestamp
   - data
2. 每个节点进入和退出时记录 trace。
3. 工具调用记录：
   - 工具名
   - 参数摘要
   - 是否成功
   - 耗时
4. CLI 增加：
   - `--trace`
   - `--trace-file path`
5. eval 输出中增加平均迭代次数、平均工具调用次数。
6. 添加测试：
   - trace 中包含关键节点
   - trace-file 能写出 JSON
7. README 增加如何用 trace 调试 Agent。

最后运行测试，并报告验证结果。
```

验收标准：
- 每次执行可复盘。
- trace 是结构化 JSON，不只是 print。
- eval 能统计成本类指标。

建议重点阅读：
- `src/gaia_graph/tracing.py`
- CLI 输出逻辑

---

## 阶段 9：强化 Answer Formatter：精确答案模式

学习目标：
- GAIA 类任务常常错在格式。
- 把“最终答案格式”单独工程化。

复制给 Codex 的提示词：

```text
请强化 `gaia_graph/` 的 Answer Formatter，让它更适合 GAIA exact-match 类答案。

要求：
1. 定义 Answer 对象：
   - value
   - confidence
   - unit
   - explanation
   - evidence_ids
   - failure_reasons
2. formatter 支持两种输出模式：
   - `concise`：只输出最终答案 value
   - `full`：输出答案、解释、证据、失败原因
3. CLI 增加 `--output concise|full|json`。
4. 实现 answer normalization：
   - 数字格式统一
   - 日期格式统一
   - 去除多余空格
5. eval 使用 concise value 做 exact match。
6. 添加测试：
   - 数字答案格式稳定
   - 日期答案格式稳定
   - full/json 输出包含证据 id
7. README 增加 exact-match 格式的重要性说明。

最后运行测试和 mini eval，并报告结果。
```

验收标准：
- 最终答案对象结构清楚。
- concise 模式适合评测。
- full/json 模式适合调试。

建议重点阅读：
- `src/gaia_graph/answer.py`
- `src/gaia_graph/nodes/formatter.py`

---

## 阶段 10：引入更多真实 GAIA 能力，但保持可测试

学习目标：
- 开始接近真实 GAIA 解题能力。
- 学会在复杂能力中保持测试边界。

复制给 Codex 的提示词：

```text
请在 `gaia_graph/` 中选择性增强真实 GAIA 能力，但必须保持 mock 测试稳定。

请优先实现以下能力中的 2-3 个，不要一次全做：
1. 更好的网页正文提取
2. PDF 文本提取
3. Excel 文件读取
4. 图片 OCR 接口抽象
5. Python 代码执行沙箱接口

要求：
1. 每个新增能力都必须：
   - 有清晰工具接口
   - 有 mock 或 fixture 测试
   - 有失败处理
   - 有 README 示例
2. 不要新增不必要依赖；如果必须新增，请说明原因和替代方案。
3. 更新 tool_router，让它能选择新增工具。
4. 更新 mini eval，加入 2-4 条对应样本。
5. 运行测试和 eval，报告新增能力对通过率的影响。

实现前请先检查当前项目结构，然后给出简短修改计划，再开始改代码。
```

验收标准：
- 新能力不是“写死 demo”，而是工具化能力。
- 每个能力都有测试。
- eval 能反映能力提升。

建议重点阅读：
- 新增工具文件
- `tool_router`
- `evals/mini_gaia.jsonl`

---

## 阶段 11：失败分析和 Agent 改进循环

学习目标：
- 学会从 eval 失败反推 Agent 改进。
- 从“堆功能”转向“基于证据优化”。

复制给 Codex 的提示词：

```text
请对 `gaia_graph/` 当前 mini eval 的失败样本做一次系统分析，并基于分析做最小改进。

要求：
1. 先运行完整测试和 mini eval。
2. 按失败原因分类，例如：
   - 工具路由错误
   - 工具结果解析错误
   - 证据不足
   - 答案格式错误
   - 推理错误
3. 只选择最高收益的 1-2 类问题修复，不要大范围重构。
4. 修复前补充或调整对应回归测试。
5. 修复后再次运行测试和 mini eval。
6. 最终报告：
   - 修改了哪些文件
   - 修复了哪类失败
   - eval 前后通过率
   - 仍然失败的样本和原因

请保持 diff 小而清晰。
```

验收标准：
- 改进来自 eval 证据，而不是凭感觉。
- 有回归测试。
- 能看到通过率或失败质量改善。

建议重点阅读：
- eval 输出
- verifier / formatter / tool_router 的修改

---

## 阶段 12：做一个学习版架构文档

学习目标：
- 把项目从“能跑”变成“你能讲清楚”。
- 形成面试、博客或作品集材料。

复制给 Codex 的提示词：

```text
请为 `gaia_graph/` 写一份学习版架构文档，帮助我理解这个项目是如何工作的。

要求：
1. 新建或更新 `gaia_graph/docs/ARCHITECTURE.md`。
2. 内容包括：
   - 项目目标
   - 为什么使用 LangGraph
   - AgentState 字段说明
   - 每个节点的职责
   - 工具系统设计
   - 证据系统设计
   - 验证循环设计
   - eval 系统设计
   - 当前限制
   - 下一步改进方向
3. 用一张 Mermaid 图描述主流程。
4. 文档要面向学习者，不要只写给已经懂代码的人。
5. 不要夸大能力，明确说明哪些是真实实现，哪些是 mock 或接口预留。
6. 最后运行测试，确保文档更新没有破坏项目。
```

验收标准：
- 你能根据文档讲清楚 Agent 的完整链路。
- 文档诚实地区分真实能力和 mock 能力。
- 有图、有状态字段、有节点说明。

建议重点阅读：
- `docs/ARCHITECTURE.md`

---

## 推荐学习节奏

第一周：
- 完成阶段 0-3。
- 重点理解 LangGraph State、Node、工具调用。

第二周：
- 完成阶段 4-7。
- 重点理解证据、附件、验证循环、评测。

第三周：
- 完成阶段 8-11。
- 重点理解 trace、exact match、失败分析。

第四周：
- 完成阶段 12。
- 写一篇项目复盘或录一个讲解视频。

---

## 每阶段通用 Codex 追加要求

如果你希望 Codex 更稳，可以在每个阶段提示词末尾追加：

```text
执行规则：
1. 先检查现有项目结构，不要盲目覆盖文件。
2. 修改前给出简短计划。
3. 保持改动小而清晰。
4. 所有测试默认使用 mock，不能依赖外部网络或真实 API key。
5. 修改完成后运行相关测试。
6. 如果测试失败，请继续修复直到通过，除非遇到明确环境阻塞。
7. 最终回复必须包含：变更文件、运行命令、测试结果、下一步建议。
```

---

## 不建议一开始做的事

- 不要一开始追完整 GAIA benchmark。
- 不要一开始接很多搜索 API、浏览器自动化、OCR、PDF、Excel。
- 不要把所有逻辑塞进一个巨大 prompt。
- 不要只看一次成功 demo，要看 eval 失败样本。
- 不要让测试依赖真实网络和真实 LLM。

先做可运行、可观测、可评测的小系统，再逐步提高能力。
