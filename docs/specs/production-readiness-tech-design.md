# 技术方案：电商问数智能体生产级能力升级

> 状态：`ready-for-agent`  
> 适用项目：`shopkeeper-agent`  
> 配套需求文档：[production-readiness-prd.md](file:///Users/taoxing/Projects/shopkeeper-agent/docs/specs/production-readiness-prd.md)

---

## 1. 总体架构与升级后工作流拓扑

### 1.1 工作流编排变更

在现有 [graph.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/graph.py) 基础上，升级为支持**多轮上下文改写双路由**与**后置可信度解释**的完整工作流：

```mermaid
flowchart TD
    START(["START"]) --> LoadHistory["加载最近 N 轮有效会话摘要"]
    LoadHistory --> RecognizeIntent["recognize_intent (意图识别与上下文改写)"]

    RecognizeIntent -->|data_query| ExtractKeywords["extract_keywords"]
    RecognizeIntent -->|analyze_previous| AnalyzePrev["analyze_previous_result (结果二次解读快路径)"]
    RecognizeIntent -->|clarify| ClarifyIntent["clarify_intent (HITL interrupt)"]
    RecognizeIntent -->|chat_or_help| HandleAnswer["handle_answer"]
    RecognizeIntent -->|out_of_scope| HandleReject["handle_reject"]

    ClarifyIntent -->|Command resume| RecognizeIntent

    ExtractKeywords --> RecallCol["recall_column (批量 Embedding)"]
    ExtractKeywords --> RecallVal["recall_value"]
    ExtractKeywords --> RecallMetric["recall_metric (批量 Embedding)"]

    RecallCol --> Merge["merge_retrieved_info"]
    RecallVal --> Merge
    RecallMetric --> Merge

    Merge --> FilterTable["filter_table"]
    Merge --> FilterMetric["filter_metric"]

    FilterTable --> CheckSuff["check_data_sufficiency"]
    FilterMetric --> CheckSuff

    CheckSuff -->|sufficient| AddCtx["add_extra_context"]
    CheckSuff -->|clarify| ClarifyIntent
    CheckSuff -->|reject| HandleReject

    AddCtx --> GenSQL["generate_sql (含上轮 SQL/口径参考)"]
    GenSQL --> ValidateSQL["validate_sql (AST + EXPLAIN)"]
    ValidateSQL -->|error != None| CorrectSQL["correct_sql"]
    CorrectSQL --> ValidateSQL
    ValidateSQL -->|valid| RunSQL["run_sql (记录 CONNECTION_ID)"]

    RunSQL --> ExtractFacts["extract_sql_facts (sqlglot AST 确定性抽取)"]
    ExtractFacts --> ExplainSum["explain_and_summarize (流式口径润色与结论)"]

    AnalyzePrev --> END(["END"])
    HandleAnswer --> END
    HandleReject --> END
    ExplainSum --> END
```

### 1.2 State 与 Runtime Context 扩展

在 [app/agent/state.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/state.py) 的 `DataAgentState` 中新增可序列化字段（均兼容 `JsonPlusSerializer`）：

- **多轮上下文与结果解读字段**：
  - `conversation_history: list[ConversationTurnSummary]`：最近 $N$ 轮有效轮次摘要（`turn_index`, `user_query`, `rewritten_query`, `intent`, `metrics_used`, `sql`, `result_preview`, `row_count`）。
  - `previous_sql: str | None`、`previous_metrics: list[str]`：供追问场景下的 `generate_sql` 保持口径一致。
  - `previous_result_rows: list[dict] | None`：供 `analyze_previous_result` 进行二次计算/解读。
  - `intent` 枚举扩展为：`data_query | analyze_previous | clarify | chat_or_help | out_of_scope`。
- **信任层字段**：
  - `sql_result: list[dict]`、`logic_card: dict`、`column_meta: list[dict]`、`warnings: list[dict]`、`summary_text: str`。

在 [app/agent/context.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/context.py) 的 `DataAgentContext` 中新增：
- `llm_gateway: LLMGateway | None`（替代散落的裸 `llm` 调用，测试时仍支持统一注入 Fake 网关）；
- `request_deadline: float`（单调时钟截止时间戳 `time.monotonic() + total_timeout`）；
- `cancel_event: asyncio.Event`、`dw_conn_tracker: ActiveQueryTracker`（用于真中断传播与 MySQL `KILL QUERY`）。

---

## 2. 底座设计：LLM 韧性网关与结构化输出（主题 4 + 5）

### 2.1 模块划分

- 新增 `app/agent/schemas.py`：集中定义全部 LLM 调用的 Pydantic v2 输出 Schema 与业务域 Validator。
- 新增 `app/agent/llm_gateway.py`：统一封装 `LLMGateway`，提供 `structured_invoke(...)`、`text_invoke(...)`、`stream_text_invoke(...)`。
- 升级 [app/agent/llm.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/llm.py)：按提供商配置初始化主/备 `ChatModel` 实例，关闭底层 SDK 隐式盲重试（`max_retries=0`），将重试、退避、熔断统一收口到 `LLMGateway`。

### 2.2 全节点 Schema、模型分层与降级矩阵

| 调用节点 | Pydantic Schema / 输出形态 | 模型档位 | 单次超时 | 失败降级策略 |
| :--- | :--- | :--- | :--- | :--- |
| `recognize_intent` | `IntentDecisionSchema`（含 `intent`, `rewritten_query`, `clarification_question`, `options`, `message`, `suggestions`） | `fast` | 15s | 纠错 1 次；仍失败兜底按 `data_query` 原问句放行 |
| `recall_column` | `KeywordListSchema`（`keywords: list[str]`） | `fast` | 12s | 纠错 1 次；失败降级仅使用上游 `jieba` 基础关键词 |
| `recall_value` | `KeywordListSchema` | `fast` | 12s | 纠错 1 次；失败降级仅使用上游 `jieba` 基础关键词 |
| `recall_metric` | `KeywordListSchema` | `fast` | 12s | 纠错 1 次；失败降级仅使用上游 `jieba` 基础关键词 |
| `filter_table` | `FilteredTablesSchema`（校验表名/列名必须属于候选集） | `fast` | 15s | 纠错 1 次；失败降级保留召回阶段 Top-3 候选表 |
| `filter_metric` | `FilteredMetricsSchema`（校验指标名必须属于候选集） | `fast` | 15s | 纠错 1 次；失败降级保留召回阶段 Top-5 候选指标 |
| `check_data_sufficiency` | `SufficiencySchema`（`action: proceed\|clarify\|reject`） | `fast` | 15s | 纠错 1 次；失败降级放行至 SQL 生成（由后续护栏兜底） |
| `generate_sql` | `SQLOutputSchema`（自动剥离 Markdown Fence + `sqlglot` 语法预检） | `strong` | 35s | 纠错 1 次；耗尽后返回结构化错误，不执行 SQL |
| `correct_sql` | `SQLOutputSchema` | `strong` | 35s | 纠错 1 次；耗尽后终止重试并反馈校验错误 |
| `explain_and_summarize` | 流式文本 + 口径润色 | `fast` | 20s | 失败/超时直接降级：仍展示结果表与 AST 确定性口径卡片 |
| `analyze_previous_result` | 流式文本分析 | `fast` | 20s | 失败返回友好提示并保留上轮表格 |

### 2.3 四层结构化输出防御栈（`structured_invoke`）

1. **自适应协议层**：根据 `provider.structured_output_mode` 配置选择：
   - `function_calling` / `json_mode`（默认，适配 DeepSeek 与主流 OpenAI 兼容网关）；
   - `json_schema`（OpenAI Strict 受限解码模式，可按模型切换）。
2. **业务域校验（Domain Validators）**：
   - 将候选表/列/指标集合通过 Pydantic `ValidationInfo.context` 传入，校验模型返回的选定项必须为候选子集；
   - `intent == "clarify"` 时强制校验 `clarification_question` 非空；
   - `SQLOutputSchema` 自动剥离 ```` ```sql ```` 包裹并用 `sqlglot.parse_one(..., read="mysql")` 校验基础语法完整性。
3. **纠错重试（Repair Retry）**：格式解析失败或 `ValidationError` 时，不立即抛错，而是把具体报错信息拼入纠错提示做 **最多 1 次** 修复调用。
4. **分级降级**：纠错仍失败时，按上表执行节点级安全降级并向 `RequestTraceCollector` 记录 `degraded_nodes` 观测标签。

### 2.4 超时、429 退避、主备切换与熔断器

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: "连续失败 >= failure_threshold (429/5xx/Timeout)"
    Open --> HalfOpen: "冷却时间 recovery_timeout_sec 到期"
    HalfOpen --> Closed: "探测请求成功"
    HalfOpen --> Open: "探测请求失败"
```

- **智能退避与错误分类**：
  - 可重试错误：`429 RateLimit`、`5xx`、`APITimeoutError`、`APIConnectionError`。采用 `指数退避 + Full Jitter`，若响应头携带 `Retry-After` 则优先尊重该等待时长（不超过剩余 Deadline）。
  - 不可重试错误：`400 BadRequest`、`401/403 AuthError`、`CancelledError` —— 立即向上抛出，绝不盲目重试。
- **主备切换（Failover）**：每个模型档位支持配置有序 `providers` 列表。主 Provider 触发熔断进入 `Open` 状态或单次耗尽重试时，自动切换至备用 Provider，并通过 `runtime.stream_writer` 发送 `status_notice` 事件通知前端。
- **并发流控与 Embedding 批处理**：
  - 进程内为 LLM 和 Embedding 分别维护 `asyncio.Semaphore(max_concurrency)`，防止高并发下雪崩。
  - 重构 [recall_column.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/nodes/recall_column.py) 与 [recall_metric.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/nodes/recall_metric.py)：将 `for keyword in keywords: await embedding_client.aembed_query(keyword)` 替换为一次批量 `await embedding_client.aembed_documents(list(keywords))`（按 `batch_size` 分片），大幅降低请求数与 429 概率。

### 2.5 配置结构扩展（`conf/app_config.yaml` / `app/conf/app_config.py`）

```yaml
llm:
  default_tier: fast
  max_concurrency: 12
  request_deadline_sec: 90
  structured_output_mode: json_mode   # json_mode | function_calling | json_schema
  providers:
    - name: deepseek-primary
      base_url: https://api.deepseek.com/v1
      api_key: ${oc.env:LLM_API_KEY, ""}
      fast_model: deepseek-chat
      strong_model: deepseek-chat
      timeout_sec:
        fast: 15
        strong: 35
      max_retries: 2
      circuit_breaker:
        failure_threshold: 5
        recovery_timeout_sec: 30
    - name: backup-gateway
      enabled: false
      base_url: ${oc.env:LLM_BACKUP_BASE_URL, ""}
      api_key: ${oc.env:LLM_BACKUP_API_KEY, ""}
      fast_model: ${oc.env:LLM_BACKUP_FAST_MODEL, "deepseek-chat"}
      strong_model: ${oc.env:LLM_BACKUP_STRONG_MODEL, "deepseek-chat"}

embedding:
  batch_size: 16
  max_concurrency: 8
  timeout_sec: 15
```

---

## 3. 全链路真中断与取消传播（主题 6）

### 3.1 取消时序架构

```mermaid
sequenceDiagram
    participant FE as "前端 (App.tsx)"
    participant API as "FastAPI (query_router)"
    participant Reg as "CancelRegistry"
    participant Graph as "LangGraph Task"
    participant DW as "DWMySQLRepository"
    participant MySQL as "MySQL 8.0 (dw)"

    FE->>API: "POST /api/query (X-Request-ID / stream)"
    API->>Reg: "register(request_id, task, cancel_event)"
    API->>Graph: "启动流式执行任务"
    Graph->>DW: "run(safe_sql)"
    DW->>MySQL: "SELECT CONNECTION_ID()"
    DW->>MySQL: "执行业务查询 SQL"

    Note over FE: "用户点击停止"
    FE->>API: "POST /api/query/{request_id}/cancel"
    FE--xAPI: "AbortController.abort() 断开 SSE"
    API->>Reg: "cancel(request_id)"
    Reg->>Graph: "task.cancel() + cancel_event.set()"

    Graph-->>DW: "抛出 asyncio.CancelledError"
    DW->>MySQL: "asyncio.shield(独立连接执行 KILL QUERY conn_id)"
    DW-->>Graph: "重新抛出 CancelledError"
    API->>API: "asyncio.shield 落库 cancelled 状态 & Langfuse outcome=cancelled"
```

### 3.2 关键实现细节

1. **双保险触发（断连监听 + 显式取消接口）**：
   - 在 [query_router.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/api/routers/query_router.py) 中，一方面启用后台协程每 `300ms` 轮询 `await request.is_disconnected()`；另一方面新增 `POST /api/query/{request_id}/cancel`（解决 Nginx/反向代理缓存导致断连信号延迟的问题）。
   - 请求启动后通过首帧 SSE 事件（如 `{"type": "meta", "request_id": "...", "thread_id": "..."}`）或响应头 `X-Request-ID` 立即让前端拿到 `request_id`。
2. **进程内取消注册表（`RequestCancellationRegistry`）**：
   - 维护 `request_id -> ActiveExecution(task, cancel_event, active_dw_conn_id)` 映射。收到取消指令后立刻调用 `cancel_event.set()` 与 `task.cancel()`。
   - **铁律**：`LLMGateway` 与所有节点的 `except Exception:` 块严禁捕获 `BaseException` 或吞掉 `asyncio.CancelledError`。
3. **MySQL 服务端真中断**：
   - 在 [DWMySQLRepository.run](file:///Users/taoxing/Projects/shopkeeper-agent/app/repositories/mysql/dw/dw_mysql_repository.py) 执行业务 SQL 前，先执行 `SELECT CONNECTION_ID()` 记录当前会话线程 ID 到 `ActiveExecution`。
   - 捕获 `asyncio.CancelledError` 时，使用 `asyncio.shield(...)` 从 `dw_mysql_client_manager` 另取一条连接执行 `KILL QUERY :conn_id`（MySQL 允许普通只读账号 `dw_readonly` 终止同一账号下的查询线程，无需额外 `SUPER` 权限），随后继续向上抛出 `CancelledError`。
4. **状态隔离与观测纯净度**：
   - [QueryService.query](file:///Users/taoxing/Projects/shopkeeper-agent/app/services/query_service.py) 的 `except asyncio.CancelledError:` 分支下，使用 `asyncio.shield` 完成两项收尾：① 将本轮 `conversation_turns` 标记为 `status="cancelled"`；② 将 `collector.outcome = "cancelled"` 上报给 Langfuse（不记为 `ERROR`），确保不触发故障率告警。

---

## 4. 多轮对话与双层 MySQL 持久化（主题 1）

### 4.1 MySQL 8.0 表结构设计（复用 `meta` 库）

在 [docker/mysql/meta.sql](file:///Users/taoxing/Projects/shopkeeper-agent/docker/mysql/meta.sql) 及独立迁移脚本中新增 4 张表，实现「业务会话记录」与「LangGraph 检查点」解耦：

```sql
-- 1. 业务会话主表
CREATE TABLE IF NOT EXISTS conversations (
    thread_id VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',
    user_id VARCHAR(64) NOT NULL DEFAULT 'anonymous' COMMENT '用户标识(来自X-User-Id)',
    title VARCHAR(120) NOT NULL DEFAULT '新会话' COMMENT '会话标题',
    last_intent VARCHAR(32) NULL COMMENT '最近一次意图',
    turn_count INT NOT NULL DEFAULT 0 COMMENT '有效轮次数',
    created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    INDEX idx_conv_user_updated (user_id, updated_at DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 2. 会话轮次明细表（支撑刷新恢复、侧边栏回看与多轮上下文构建）
CREATE TABLE IF NOT EXISTS conversation_turns (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL,
    request_id VARCHAR(64) NOT NULL,
    trace_id VARCHAR(64) NOT NULL,
    turn_index INT NOT NULL,
    user_query TEXT NOT NULL COMMENT '用户本轮输入',
    rewritten_query TEXT NULL COMMENT '上下文改写后完整问句',
    intent VARCHAR(32) NULL,
    status VARCHAR(24) NOT NULL COMMENT 'running|clarifying|succeeded|rejected|answered|cancelled|error',
    final_sql TEXT NULL,
    logic_card_json JSON NULL COMMENT '查询口径卡片',
    summary_text TEXT NULL COMMENT '自然语言业务结论',
    result_preview_json JSON NULL COMMENT '结果预览(截断前100行)与列元信息',
    steps_json JSON NULL COMMENT '执行进度与耗时',
    trace_json JSON NULL COMMENT '诊断摘要',
    feedback_score TINYINT NULL COMMENT '1点赞/0点踩',
    feedback_comment VARCHAR(500) NULL,
    created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    UNIQUE KEY uk_thread_turn (thread_id, turn_index),
    INDEX idx_turn_request (request_id),
    INDEX idx_turn_trace (trace_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 3. LangGraph Checkpointer 持久化表（仅负责 HITL 澄清断点恢复）
CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
    thread_id VARCHAR(64) NOT NULL,
    checkpoint_ns VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(64) NOT NULL,
    parent_checkpoint_id VARCHAR(64) NULL,
    type VARCHAR(32) NULL,
    checkpoint LONGBLOB NOT NULL,
    metadata_type VARCHAR(32) NULL,
    metadata LONGBLOB NULL,
    created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes (
    thread_id VARCHAR(64) NOT NULL,
    checkpoint_ns VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(64) NOT NULL,
    task_id VARCHAR(64) NOT NULL,
    idx INT NOT NULL,
    channel VARCHAR(128) NOT NULL,
    type VARCHAR(32) NULL,
    value LONGBLOB NOT NULL,
    task_path VARCHAR(255) NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

### 4.2 `MySQLCheckpointSaver` 与并发互斥

- 在 [app/agent/checkpointer.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/agent/checkpointer.py) 中新增 `MySQLCheckpointSaver(BaseCheckpointSaver[str])`（配置 `checkpointer.backend: mysql` 时启用），复用 `meta_mysql_client_manager` 的异步 SQLAlchemy 引擎与 `JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)`，实现 `aget_tuple` / `alist` / `aput` / `aput_writes` / `adelete_thread`。本地开发仍保留 `sqlite` 与 `memory` 模式。
- **同一会话并发保护**：在服务层维护单机/数据库行级锁语义（如更新 `conversations` 或内存线程锁），同一 `thread_id` 上一轮处于 `running` 时拒绝并发写入，返回 `409 Conflict`。

### 4.3 多轮上下文构造与双路由逻辑

1. **历史上下文窗口**：新请求进来时，查询 `conversation_turns` 中该 `thread_id` 下最近 $N=5$ 轮 `status == "succeeded"` 的记录（**严格过滤 `cancelled` 与 `error` 轮次**），提取精简摘要注入 `DataAgentState.conversation_history`。
2. **上下文改写与双路由**（在 `recognize_intent` 中完成）：
   - **查库追问（`data_query`）**：将指代/省略补充完整（例如上轮“2025 Q1 各大区 GMV”，本轮“按月拆一下” → 改写为“统计 2025 年第一季度各大区按月拆分的 GMV”），同时保留 `previous_sql` 供 `generate_sql` 参考，防止指标口径漂移。
   - **纯解读追问（`analyze_previous`）**：当用户问“第一名占多少”“帮我写一段汇报总结”且存在上轮 `result_preview_json` 时，跳过召回与 SQL 链路，直接进入 `analyze_previous_result` 节点流式回答。
3. **跨轮状态重置**：非 `Command(resume=...)` 的新提问进入图时，显式清空上一轮残留的 `clarification_history`、`clarification_round`、`error`、`retry_count`，避免旧澄清历史串入新追问。

### 4.4 REST API 与前端多会话交互

- **后端新增接口**：
  - `GET /api/conversations`（按 `X-User-Id` 过滤，分页返回会话列表）；
  - `GET /api/conversations/{thread_id}/turns`（返回完整历史轮次用于前端消息还原）；
  - `PATCH /api/conversations/{thread_id}`（重命名标题）；
  - `DELETE /api/conversations/{thread_id}`（删除会话并清理对应 checkpoint）。
  - 升级 `POST /api/query`：非澄清回复时也可传入已有 `thread_id` 以继续多轮对话；未传则自动创建新 `conversations` 记录。
- **前端改动**：
  - 本地生成并持久化 `X-User-Id`（若无登录态），所有请求自动携带。
  - [App.tsx](file:///Users/taoxing/Projects/shopkeeper-agent/frontend/src/App.tsx) 左侧边栏改造为「新会话按钮 + 历史会话列表 + 样例折叠区」，点击历史会话拉取 `/turns` 还原消息气泡与未完成的澄清态。

---

## 5. 运营基础信任层设计（主题 2）

### 5.1 确定性 AST 抽取器（`app/core/sql_explainer.py`）

为防止模型“照着用户问题脑补口径”，新增 `extract_sql_facts(safe_sql, query, table_infos, metric_infos, rows)`，基于 `sqlglot` AST 与元数据**纯代码确定性生成**：

```python
class LogicCard(TypedDict):
    metrics: list[dict]        # [{"name": "GMV", "certified": True, "definition": "..."}]
    time_range: str | None     # 从 WHERE 中的 date_id/year/quarter/month 提取
    filters: list[str]         # 实际生效的 WHERE 条件（如 "region_name = '华东'"）
    dimensions: list[str]      # GROUP BY 维度
    order_and_limit: str       # 如 "按 GMV 降序，最多展示 1000 行"
    source_tables: list[str]   # AST 中引用的真实表名

class ColumnMeta(TypedDict):
    key: str                   # SQL 输出列名
    label: str                 # 元数据中文名 / 语义别名
    format: str                # currency | percent | integer | number | text

class ResultWarning(TypedDict):
    level: str                 # info | warning
    code: str                  # TRUNCATED | EMPTY | HIGH_NULL | FILTER_GAP
    message: str               # 面向运营的人话提示
```

**四类预警确定性触发规则**：
1. `TRUNCATED`：`len(rows) >= app_config.sql_security.max_limit`（当前为 `1000`）。
2. `EMPTY`：`len(rows) == 0`。
3. `HIGH_NULL`：任意度量列或分组列空值比例 `> 20%`。
4. `FILTER_GAP`：用户问句中识别到明确实体/时间约束（如召回命中的高置信取值），但 AST `WHERE` 中未出现对应过滤条件时提示核对。

### 5.2 轻量流式总结节点（`explain_and_summarize`）

- **严格输入隔离**：只向 LLM 传入 `LogicCard` 硬事实 + `rows[:20]`（或聚合统计摘要），要求模型输出：
  1. 一段简洁人话版口径说明（仅润色 AST 条件，严禁新增未出现在 `LogicCard` 中的过滤项）；
  2. 2~3 句业务结论（所有数值必须出自输入数据）。
- **流式推送**：通过 `stream_writer` 实时下发 `summary_delta`，与降级解耦——即使 LLM 超时或失败，前端仍能完整渲染确定性 `LogicCard`、预警条与中文表格。

### 5.3 SSE 协议与前端渲染顺序

向后兼容扩展 SSE 事件类型（同步更新 [frontend/src/types/agent.ts](file:///Users/taoxing/Projects/shopkeeper-agent/frontend/src/types/agent.ts)）：
- `meta`：`{"type": "meta", "request_id": "...", "thread_id": "..."}`（首帧下发，供取消按钮使用）
- `status_notice`：`{"type": "status_notice", "message": "..."}`（429 重试/切备提示）
- `logic_card`：`{"type": "logic_card", "logic_card": {...}, "column_meta": [...], "warnings": [...]}`
- `summary_delta` / `summary_done`：流式业务结论文本
- `cancelled`：`{"type": "cancelled", "message": "已停止本次查询"}`

[MessageBubble.tsx](file:///Users/taoxing/Projects/shopkeeper-agent/frontend/src/components/MessageBubble.tsx) 渲染顺序调整为：**业务结论摘要 → 风险预警条（如有）→ 查询口径卡片 → 中文格式化结果表格 → 可折叠执行详情（含原始 SQL 与 Langfuse 链接）**。

---

## 6. L1~L4 全链路评测体系设计（主题 3）

### 6.1 目录结构

```text
evals/
├── datasets/
│   ├── single_turn_v1.yaml      # 单轮明确问数、聚合、排序、TopN（带标准 SQL）
│   ├── boundary_v1.yaml         # 歧义澄清、缺失字段拒答、闲聊/越界拦截
│   └── multi_turn_v1.yaml       # 多轮追问脚本（改条件、加维度、纯解读）
├── evaluators/
│   ├── sql_equivalence.py       # SQL 执行结果等价性对比（EX）
│   ├── recall_eval.py           # 表/字段/指标 Recall@K 与过滤保留率
│   ├── faithfulness_eval.py     # 结论数字溯源校验 + 可选 LLM-as-a-Judge
│   └── diff_reporter.py         # 基线对比 Markdown/JSON Diff 生成器
├── runner.py                    # 统一 CLI 评测入口（支持写入 Langfuse Experiment）
├── export_bad_cases.py          # 从日志/Langfuse 导出 score=0 点踩记录为候选集
└── reports/                     # 评测报告与基线快照存储
```

### 6.2 分层评测指标与 SQL 等价性（EX）算法

- **L1 确定性单元门禁（0 LLM 成本，CI 必跑）**：测试 `SQLSecurityGuard`、`extract_sql_facts`、Schema 校验与降级逻辑、熔断器状态机、取消注册表与 `KILL QUERY` 行为。
- **L2 分层端到端黄金集（连接 `docker/mysql/dw.sql` 可复现测试库执行）**：
  - **意图/路由准确率**：预测 `intent` 与预期一致率；
  - **召回/过滤 Recall**：标准 SQL 依赖的表与指标在 `table_infos` / `metric_infos` 中的覆盖率；
  - **SQL 执行准确率（EX）**：分别执行生成 SQL 与黄金 SQL，按以下规则比对结果集：
    1. 忽略列别名与列顺序（对每行按值序列规范化排序或映射匹配）；
    2. 浮点数允许 `abs(a - b) <= 1e-4` 误差，`Decimal` / `int` 统一转精确数值；
    3. 若标准 SQL 无 `ORDER BY`，对结果集做多重集（Multiset）无序比对；有 `ORDER BY`（含 `LIMIT` TopN）则严格按行序比对。
  - **工程效率指标**：首次 SQL 校验通过率（不进 `correct_sql`）、P50/P95 延迟、平均 Token 消耗。
  - **多轮脚本指标**：多轮场景逐轮执行，任一前置轮失败记录断点原因，统计整段对话通过率与“纯解读轮”路由准确率。
- **L3 信任层忠实度**：
  - **确定性数字溯源**：正则抽取 `summary_text` 中的数值（排除日期/年份/排名序号等非度量），校验其必须在真实结果集或派生基础算子（合计/均值/占比）中可验证；
  - **口径一致性 Judge（可选开启）**：用独立 Judge 模型对比 `safe_sql` 与 `LogicCard`/总结文本，检查是否存在漏报或编造过滤条件。
- **L4 基线 Diff 与 Bad Case 反哺**：
  - `python -m evals.runner --dataset all --baseline evals/reports/baseline.json --langfuse-run` 输出总分变化表 + **Improved / Regressed 用例清单**，并同步创建 Langfuse Dataset Run；
  - `python -m evals.export_bad_cases --days 7` 拉取 `score == 0` 的点踩 Trace，脱敏生成标准 YAML 模板供研发补充标准 SQL 后并入 `datasets/`。

---

## 7. Testing Decisions

沿用 [intent-recognition-and-observability.md](file:///Users/taoxing/Projects/shopkeeper-agent/docs/specs/intent-recognition-and-observability.md) 的**最高层行为接缝**测试原则，不耦合内部私有函数：

1. **后端 HTTP / SSE 主接缝（`tests/test_production_readiness.py`）**：
   - 利用 FastAPI 依赖注入 + `LLMGateway` Fake 实现 + 内存/测试 MySQL，端到端测试：
     - 结构化输出非法 JSON 触发 1 次纠错恢复、以及纠错失败后的节点安全降级；
     - 注入 `429`/超时模拟主通道熔断并自动切至备用通道，验证 `status_notice` 下发与熔断恢复；
     - 发起查询后调用 `POST /api/query/{request_id}/cancel`（或断开流），验证 `DWMySQLRepository` 触发 `KILL QUERY`、会话轮次落库 `cancelled`、Langfuse 记录 `outcome="cancelled"`，且后续追问不引用已取消轮次；
     - 多轮连续提问与刷新恢复（`GET /api/conversations`、`/turns`），验证 `data_query` 改写、`analyze_previous` 不查 DW 库、`X-User-Id` 隔离与同 `thread_id` 并发返回 `409`；
     - AST `LogicCard` 与 4 类预警（截断/空结果/高 NULL/筛选缺失）在真实 SSE 事件中的准确输出。
2. **前端契约与构建验证**：
   - 扩展 `agentReducer` 纯函数单测，覆盖 `meta`、`status_notice`、`logic_card`、`summary_delta`、`cancelled` 事件流转；执行 `tsc --noEmit` 与 `vite build` 门禁。

---

## 8. 分阶段实施清单与关键避坑指南

### 8.1 实施顺序

- **Phase 1（底座先行）**：`app/agent/schemas.py`、`app/agent/llm_gateway.py`、更新 `app/agent/llm.py` 与 9 个已有节点、Embedding 批处理、`RequestCancellationRegistry`、`DWMySQLRepository` `KILL QUERY`、`query_router.py` cancel 路由与断连监听。
- **Phase 2（评测基线）**：搭建 `evals/` 目录、编写 `single_turn_v1.yaml` / `boundary_v1.yaml`、运行并冻结基线报告。
- **Phase 3（多轮 + 信任层）**：更新 `docker/mysql/meta.sql`、实现 `MySQLCheckpointSaver` 与 `ConversationRepository/Service`、扩展 `recognize_intent` 与新增 `analyze_previous_result`、`app/core/sql_explainer.py`、`explain_and_summarize`、升级前端侧边栏历史列表与 `MessageBubble.tsx`。
- **Phase 4（评测闭环补全）**：补充 `multi_turn_v1.yaml`、`faithfulness_eval.py`、Langfuse Dataset 同步与 `export_bad_cases.py`。

### 8.2 关键避坑指南

1. **`CancelledError` 严禁被吞**：Python 3.14 中 `asyncio.CancelledError` 继承自 `BaseException`，但若任意重试装饰器、LangGraph 回调或节点写了 `except BaseException:` 或在 `finally` 中 `return`，会导致取消失效。
2. **Checkpointer 序列化边界**：新增 State 字段（如 `result_preview`）中的 `Decimal`、`date`、`datetime` 必须在入 State 前转为原生 `float`/`int`/`str`，否则 `JsonPlusSerializer` 序列化会失败。
3. **`sqlglot` 方言一致性**：[sql_security.py](file:///Users/taoxing/Projects/shopkeeper-agent/app/core/sql_security.py) 与 `sql_explainer.py` 必须统一使用 `dialect="mysql"`，避免反引号与 MySQL 日期函数解析偏差。
4. **表结构非原地修改**：多轮状态下 `table_infos` / `metric_infos` 继续严格保持不可变构造（返回新对象），防止 Checkpointer 快照污染。
