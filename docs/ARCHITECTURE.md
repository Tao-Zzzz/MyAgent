# Gaia Graph 架构说明

本文档面向学习者，目标是把 `gaia_graph` 从“能跑的 Demo”解释成一个可以讲清楚的 LangGraph Agent 小项目。它不是完整 GAIA benchmark 解题系统，而是一个可测试、可观察、可逐步扩展的 GAIA 风格智能体骨架。

## 项目目标

`gaia_graph` 的目标是实现一个小而完整的问题回答 Agent：

- 接收一个问题和可选附件。
- 通过 LangGraph 把规划、工具选择、工具执行、证据整理、求解、验证和格式化拆成独立节点。
- 默认使用 mock 模式，保证测试不依赖网络和真实 API key。
- 用本地 mini eval 检查能力变化，而不是只看一次演示输出。
- 把最终答案拆成 `Answer.value` 和解释信息，方便 exact-match 类评测。

当前实现偏教学和可测试。它已经有真实代码路径、真实 CLI、真实 LangGraph 图、真实本地工具、CSV 聚合问答、轻量网页搜索/抓取函数和 OpenAI-compatible 模型客户端；但默认网页搜索是 mock，PDF 解析是轻量实现，工具路由主要是规则匹配，还不是完整的通用 GAIA 解题器。

## 为什么使用 LangGraph

普通 LLM 调用通常是“一次 prompt -> 一次回答”。GAIA 风格任务经常需要更多步骤：判断是否要查资料、读附件、调用计算工具、记录证据、验证答案格式，再决定是否重试。

LangGraph 适合这个项目，因为它提供了三个关键概念：

- **State**：所有节点共享同一个 `AgentState`，每个节点只更新自己负责的字段。
- **Node**：每一步都是一个函数，例如 `tool_router` 只负责选工具，`verifier` 只负责检查。
- **Conditional edge**：验证失败时可以回到前面的节点重试，而不是线性走完。

这个项目故意把节点写得比较小，方便学习每一步如何改变状态。

## 主流程

```mermaid
flowchart TD
    START([START]) --> planner[planner]
    planner --> tool_router[tool_router]
    tool_router --> tool_executor[tool_executor]
    tool_executor --> researcher[researcher]
    researcher --> solver[solver]
    solver --> verifier[verifier]
    verifier -- passed --> formatter[formatter]
    verifier -- failed and iteration < max_iterations --> tool_router
    verifier -- failed and max reached --> formatter
    formatter --> END([END])
```

图的入口在 `src/gaia_graph/graph.py`。`build_graph()` 创建节点和边，`run_graph()` 创建初始状态并调用编译后的图。

## AgentState 字段说明

`AgentState` 定义在 `src/gaia_graph/state.py`，它是整个图的共享内存。重要字段如下：

| 字段 | 作用 |
| --- | --- |
| `question` | 用户输入的问题，初始化时会去掉首尾空白。 |
| `plan` | 规划节点生成的解题计划。mock 模式下是确定性文本，real 模式下来自模型。 |
| `draft_answer` | 求解节点生成的中间答案，还不是最终输出格式。 |
| `final_answer` | 格式化后的最终字符串，CLI 默认打印这个字段。 |
| `answer` | 结构化 `Answer` 对象，包含 value、confidence、unit、explanation、evidence_ids 和 failure_reasons。 |
| `output_mode` | 控制最终渲染方式：`concise`、`full` 或 `json`。 |
| `logs` | 每个节点追加的简短执行日志，测试和调试可以读取。 |
| `model_client` | 模型客户端接口，可能是 `MockModelClient` 或 `OpenAIModelClient`。 |
| `tool_calls` | `tool_router` 选出的结构化工具调用列表。 |
| `tool_results` | `tool_executor` 执行工具后的结构化结果列表。 |
| `evidence` | `researcher` 从网页工具结果中整理出的证据记录。 |
| `verification` | `verifier` 写入的检查结果，例如是否通过和失败原因。 |
| `attachments` | CLI 或 API 传入的附件路径列表。 |
| `parsed_files` | 文件工具解析 TXT、CSV、PDF 后生成的文件摘要。 |
| `workspace` | 附件读取的工作区边界，用来限制文件访问范围。 |
| `use_real_search` | 是否让 `web_search` 使用实时 DuckDuckGo HTML 搜索。默认关闭，保证测试稳定。 |
| `iteration` | 验证循环已经运行的次数。 |
| `max_iterations` | 允许的最大验证次数，避免无限循环。 |
| `verifier_passed` | 当前草稿是否通过验证。 |
| `failure_reasons` | 验证失败原因，会进入最终结构化答案。 |
| `trace_enabled` | 是否记录结构化 trace。 |
| `trace` | 节点 enter/exit 和工具调用事件列表。 |

学习时可以把 `AgentState` 理解成一张工作表：每个节点读已有列，然后填入少数新列。

## 节点职责

### planner

文件：`src/gaia_graph/nodes/planner.py`

`planner` 调用 `model_client.plan(question)` 生成计划，并把计划写入 `state["plan"]`。mock 模式下计划是固定模板；real 模式下会调用 OpenAI-compatible chat model。

### tool_router

文件：`src/gaia_graph/nodes/tool_router.py`

`tool_router` 采用混合路由：已知高置信场景先走确定性规则；如果没有规则命中，再调用 `model_client.select_tools()` 让模型输出 JSON 工具调用建议。模型建议必须经过 `src/gaia_graph/tool_selection.py` 的白名单和参数校验，执行器不会直接执行任意模型输出。

当 verifier 触发 retry 时，`tool_router` 会把上一轮工具结果、错误和失败原因作为 observations 传回 `select_tools()`，让模型基于反馈改选下一步工具。router 还会拦截历史上已经失败过的相同工具调用，避免无限重复。

当前规则和模型白名单支持：

- 算术表达式，例如 `2 + 3 * 4`。
- 自然语言数学短语，例如 `sum of 2 and 3`、`square root of 16`。
- 日期差、年份差、weekday。
- 文本搜索格式，例如 `find "x" in "text"`。
- 包含 `web search`、`evidence`、`source` 等提示的网页证据问题。
- 根据附件扩展名选择 TXT、CSV、PDF 解析工具。
- 当状态允许时，把网页证据问题路由到真实搜索；默认仍走 mock 搜索。

这里还不是“模型自主规划工具”。它是确定性路由，优点是测试稳定，缺点是覆盖面有限。

### tool_executor

文件：`src/gaia_graph/nodes/tool_executor.py`

`tool_executor` 遍历 `tool_calls`，调用 `execute_tool()`，把每次结果写成 `ToolResult`。工具异常不会直接让程序崩溃，而是变成 `success=False` 和 `error` 字段，交给后面的 verifier 判断。

如果开启 trace，它还会记录每个工具的名称、参数摘要、成功状态、耗时和错误。

### researcher

文件：`src/gaia_graph/nodes/researcher.py`

`researcher` 把工具结果整理成更适合 Agent 使用的结构：

- `web_search` 和 `web_fetch` 的结果会变成 `Evidence`。
- `read_text_file`、`read_csv_file`、`pdf_extract_text` 的结果会变成 `ParsedFile`。

这个节点的价值是把“工具原始输出”和“后续推理材料”分开，避免所有内容都混在一个大字符串里。

### solver

文件：`src/gaia_graph/nodes/solver.py`

`solver` 生成 `draft_answer`。它的优先级是：

1. 如果有证据，生成 evidence-backed draft。
2. 如果有解析后的文件，先尝试回答窄范围文件问题，例如 CSV 最大值、最小值、平均值、行数，以及文本/PDF 中的 `answer is ...` 模式；否则生成 file-backed summary draft。
3. 如果有普通工具结果，生成 tool-backed draft。
4. 否则调用模型客户端生成 model-backed draft。

当前 solver 很轻量，主要展示如何把不同来源的材料合成草稿；它不是复杂推理器。

### verifier

文件：`src/gaia_graph/nodes/verifier.py`

`verifier` 做轻量一致性检查：

- 是否有草稿答案。
- 工具是否有错误。
- 有工具结果时，草稿是否使用了工具结果。
- 需要证据时，是否真的收集到证据。
- 证据是否有 URL 或 source id。
- 文件解析结果是否进入草稿。

它还会递增 `iteration`。如果失败且还没到 `max_iterations`，LangGraph 条件边会回到 `tool_router` 再试一次。

### formatter

文件：`src/gaia_graph/nodes/formatter.py`

`formatter` 把 `draft_answer` 转成结构化 `Answer`，再根据输出模式渲染 `final_answer`。这一步对 GAIA 风格 exact-match 很重要，因为评测通常只需要一个规范化后的短答案，而不是长解释。

## 工具系统设计

工具的基础类型定义在 `src/gaia_graph/tools/base.py`：

- `ToolCall`：工具名称和参数。
- `ToolResult`：工具名称、成功状态、输出文本、错误和可选结构化数据。

实际工具主要在 `src/gaia_graph/tools/local.py`、`files.py`、`web.py`：

| 工具 | 当前能力 | 说明 |
| --- | --- | --- |
| `calculator` | 真实本地实现 | 使用 AST 安全计算简单算术表达式。 |
| `date_tool` | 真实本地实现 | 支持 date difference、year difference、weekday。 |
| `text_search` | 真实本地实现 | 在给定字符串中找关键词位置。 |
| `python_eval` | 真实本地实现 | 只允许表达式、白名单函数和 `math` 模块，不能 import 或访问文件。 |
| `read_text_file` | 真实本地实现 | 读取工作区内 UTF-8 文本。 |
| `read_csv_file` | 真实本地实现 | 读取 CSV 并总结行列数，solver 可基于解析内容回答简单聚合问题。 |
| `pdf_extract_text` | 轻量真实实现 | 从简单 PDF stream 中提取文本，不等价于完整 PDF 解析器。 |
| `web_search` | mock 默认，真实搜索可选 | 默认返回确定性 mock 结果；`--real-search` 可使用 DuckDuckGo HTML 搜索。 |
| `web_fetch` | 轻量真实实现 | 可以抓取 URL 并提取标题和短文本，但当前路由默认不会自动大量使用它。 |
| `summarize_table` | 真实本地实现 | 返回表格行列摘要。 |

工具系统的关键设计是：节点之间传结构化对象，而不是把工具调用塞进 prompt 文本。这样测试可以直接断言工具调用和工具结果。

## 证据系统设计

证据类型定义在 `src/gaia_graph/evidence.py`。一个 `Evidence` 包含：

- `source_type`
- `title`
- `snippet`
- `retrieved_at`
- `url`
- `source_id`

`reference` 属性会返回 `url` 或 `source_id`。verifier 会检查证据是否有可引用来源。

当前证据系统是真实结构，但默认 `web_search` 数据是 mock。`--real-search` 可以走 DuckDuckGo HTML 搜索，但它仍是轻量适配器，还没有搜索 API key 管理、浏览器自动化或多网页检索策略。

## Grounding 设计

本地知识库问答会把命中的 chunk 写成结构化 `GroundingClaim`，字段包括：

- `claim`：答案中被引用的关键结论文本。
- `source_ref`：例如 `file-1#chunk-2` 的稳定片段引用。
- `source_path`：来源文件路径。
- `source_text`：检索命中的原始片段。
- `score`：本地检索分数。

`verifier` 不只检查答案是否包含文件 summary，还会检查 grounded answer 是否引用了 `source_ref`、来源文件是否确实被解析、`claim` 是否能在 `source_text` 中找到，以及答案是否包含被引用的来源片段。这样可以把“看起来引用了文件”和“答案确实绑定到检索 chunk”区分开。

## 验证循环设计

验证循环由两部分组成：

1. `verifier` 节点判断是否通过，并写入 `verifier_passed`、`failure_reasons`、`iteration`。
2. `graph.py` 中的 `_route_after_verifier()` 决定下一步：
   - 通过：去 `formatter`。
   - 失败但没到最大次数：回到 `tool_router`。
   - 失败且达到最大次数：去 `formatter`，带着失败原因输出当前最佳答案。

这个循环展示了 LangGraph 相比线性脚本的优势：流程可以根据状态分支。当前 verifier 的规则仍然很轻量，主要检查“工具/证据/文件结果有没有被使用”，还不会判断复杂事实是否真的正确。

## Eval 系统设计

eval 代码在 `src/gaia_graph/eval.py`，样本在 `evals/mini_gaia.jsonl`。

每条样本包含：

- `id`
- `question`
- `expected_answer`
- `category`
- `attachments`
- `notes`

`run_eval()` 对每个样本调用 `answer_question()`，取 `response.answer_object.value` 做 normalized exact match。输出包括准确率、平均 iteration、平均工具调用数，以及每条样本的 pass/fail。

这个 eval 的意义不是证明 Agent 已经能解决完整 GAIA，而是提供一个小型回归基准。每次新增能力或修复失败样本，都应该让 mini eval 说明结果有没有变好。

## 模型客户端

模型抽象在 `src/gaia_graph/models.py`：

- `ModelClient` 是协议接口，只要求 `plan()` 和 `solve()`。
- `MockModelClient` 是默认测试客户端，输出确定性文本。
- `OpenAIModelClient` 使用 `langchain_openai.ChatOpenAI`，需要 `.env` 中配置 `OPENAI_API_KEY`。

节点只依赖 `ModelClient` 接口，不直接依赖具体 SDK。这样 mock 测试和 real 模式可以共用同一套图。

## CLI 和公共接口

公共函数在 `src/gaia_graph/agent.py`：

- `answer_question()`：创建附件、运行图、返回 `AgentResponse`。
- `AgentResponse`：把最终答案、结构化答案、日志、证据、解析文件、验证结果和 trace 一起返回。

CLI 在 `src/gaia_graph/cli.py`，支持：

- `python -m gaia_graph "question"`
- `--mock` / `--real`
- `--model`
- `--file`
- `--show-evidence`
- `--max-iterations`
- `--trace`
- `--trace-file`
- `--output concise|full|json`

## 可观测性

trace 类型在 `src/gaia_graph/tracing.py`。开启 trace 后，图会记录：

- 节点进入事件。
- 节点退出事件和更新字段。
- 工具调用事件，包括工具名、参数摘要、成功状态、耗时和错误。

这比只打印日志更适合调试和测试，因为 trace 是结构化 JSON。

## 当前限制

这个项目有意保持小而可测，因此限制也很明确：

- 工具路由已经支持“规则优先 + 模型 JSON 建议 + 白名单校验”，但还不是完整的长期自主任务规划器。
- 默认网页搜索是 mock；真实搜索需要显式使用 `--real-search`，且网络结果不稳定。
- `web_fetch` 只是轻量 HTML 提取，没有反爬处理、浏览器渲染、重定向策略或内容可信度判断。
- PDF 解析是轻量实现，只适合简单文本 PDF。
- verifier 只做浅层一致性检查，不做复杂事实核验。
- solver 能处理窄范围 CSV/PDF/TXT 问答，但不具备通用多步推理和反思能力。
- mini eval 很小，只覆盖项目当前可测试能力。
- real LLM 模式需要 API key，测试默认不覆盖真实模型输出质量。

## 下一步改进方向

建议按“可测能力”逐步增强：

- 把当前 retry-aware tool selection 扩展成更完整的长期 task loop，例如 observe -> decide -> act -> verify -> revise，并记录每步选择依据。
- 接入真实搜索 API，同时保留 mock 搜索用于测试。
- 增加更可靠的网页读取层，例如超时、重试、来源去重、正文抽取质量评分。
- 引入可选 PDF/Excel/OCR 依赖，但保持无依赖路径可测试。
- 让 verifier 输出更具体的修复建议，例如“需要重新查证据”或“答案格式不符合 exact match”。
- 扩大 `mini_gaia.jsonl`，按失败类别建立回归样本。
- 增加端到端 trace 分析工具，把失败样本的节点路径和工具输出汇总成报告。
- 为 real 模式增加少量人工验收样例，但不要让 CI 依赖真实网络或 API key。

## 一句话链路

用户问题进入 `answer_question()` 后，`run_graph()` 初始化 `AgentState`，LangGraph 依次执行 planner、tool_router、tool_executor、researcher、solver 和 verifier；如果验证失败且还能重试，就回到工具路由，否则进入 formatter，把草稿转成结构化 `Answer` 和最终输出。测试和 eval 默认走 mock 路径，所以每次改动都可以稳定验证。
