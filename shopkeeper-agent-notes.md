# `shopkeeper-agent` 项目分析与 AI Agent 进阶学习笔记

> **仓库地址**：<https://github.com/didilili/shopkeeper-agent>  
> **配套教程**：[ai-agents-from-zero · 实战项目-电商问数](https://didilili.github.io/ai-agents-from-zero/#/%E5%AE%9E%E6%88%98%E9%A1%B9%E7%9B%AE-%E7%94%B5%E5%95%86%E9%97%AE%E6%95%B0/0-%E5%89%8D%E8%A8%80)  
> **记录日期**：2026-11-25  
> **用途**：记录 `shopkeeper-agent` 的业务背景、架构拆解、技术栈清单、已知源码问题，以及对标 **AI Agent 开发岗位** 的能力缺口与后续二开升级计划。

---

## 1. 业务背景与业务价值

### 1.1 业务背景（解决什么痛点）
面向电商经营分析的 **ChatBI / 智能问数（NL2SQL）** 场景：
- **传统取数效率低**：固定 BI 看板无法满足临时、多维交叉下钻需求；业务人员不懂 SQL，只能提工单排期找数分/数仓写 SQL，导致决策滞后、数据团队被重复提数需求淹没。
- **大模型直出 SQL 的 4 大难题**：
  1. **Schema 过大**：真实数仓表多字段多，全量塞进 Prompt 成本高且易干扰注意力。
  2. **业务口径不统一**：业务黑话（如“成交总额”“客单价”）与底层字段/标准指标（`GMV`、`AOV`）易产生口径漂移。
  3. **值域幻觉**：用户说“华北地区”，库里实际存 `'华北'`，不对齐真实枚举值会导致 `WHERE` 查空。
  4. **JOIN 路径易遗漏**：主外键很少出现在自然语言问题里，单靠向量检索极易漏掉关联键。

### 1.2 核心业务价值
- **对业务方（运营 / 掌柜 / 管理层）**：零 SQL 门槛自助取数，将小时/天级排期压缩至秒级对话式查询，加速经营决策。
- **对数据团队（数分 / 数仓）**：承接高频临时取数，释放人力聚焦元数据治理、指标体系建设与深度分析。
- **对企业数据资产**：将表结构、字段别名、标准指标口径与真实枚举值沉淀为统一元数据知识库，保障口径一致。
- **可观测与信任度**：前端实时展示 LangGraph 节点执行进度，后台经 `EXPLAIN` 校验与修正后执行，降低 AI 幻觉风险。

---

## 2. 项目核心架构速览

### 2.1 离线主线：元数据知识库构建
- **入口**：`app/scripts/build_meta_knowledge.py` → `app/services/meta_knowledge_service.py`
- **数据底座**：电商星型数仓 `dw`（`fact_order` + `dim_region` / `dim_customer` / `dim_product` / `dim_date`）+ 元数据库 `meta`（`table_info` / `column_info` / `metric_info` / `column_metric`）。
- **三套存储分工**：
  - **MySQL (`meta`)**：保存权威结构化元数据，并回查 `dw` 补齐真实字段类型和抽样样例值。
  - **Qdrant**：字段与指标分集合存储（`column_info_collection` / `metric_info_collection`）；按 `name`、`description`、`alias` 拆成多条独立向量点提升语义召回率。
  - **Elasticsearch (`value_index`)**：对 `meta_config.yaml` 中 `sync: true` 的维度列同步真实枚举值，使用 `ik_max_word` 中文分词实现值域检索。

### 2.2 在线主线：LangGraph 12 节点工作流
- **编排入口**：`app/agent/graph.py`

```text
START
  └─► extract_keywords (Jieba TF-IDF 词性过滤 + 原始 query 兜底)
        ├──► recall_column (LLM 扩词 -> TEI -> Qdrant 字段检索)
        ├──► recall_metric (LLM 扩词 -> TEI -> Qdrant 指标检索)
        └──► recall_value  (LLM 扩词 -> ES 全文值域检索)
              └─► merge_retrieved_info (合并去重 + 补齐指标依赖列 + 回填命中取值 + 强制补齐主外键)
                    ├──► filter_table  (LLM 精选必要表/字段，代码裁剪结构)
                    └──► filter_metric (LLM 精选必要指标)
                          └─► add_extra_context (注入当前日期/季度 + DB 方言/版本)
                                └─► generate_sql -> validate_sql (MySQL EXPLAIN)
                                      ├─ 无误 ──────────────────► run_sql ─► END
                                      └─ 有误 ─► correct_sql ───► run_sql ─► END
```

---

## 3. 本项目能学到的技术栈清单（基础学习阶段）

### 3.1 AI / Agent 编排层
- [ ] **LangGraph 1.x**：`StateGraph`、`TypedDict State`、`Runtime Context` 依赖注入与状态解耦
- [ ] **图拓扑模式**：并行扇出/扇入（Fan-out/Fan-in）、条件边（Conditional Edges）
- [ ] **流式输出**：节点内 `runtime.stream_writer` + `graph.astream(..., stream_mode="custom")`
- [ ] **LangChain 1.x**：`init_chat_model` 接入 OpenAI 兼容模型、LCEL 管道（`PromptTemplate | llm | Parser`）
- [ ] **Prompt 工程**：`.prompt` 模板化管理、YAML 序列化 Schema 注入、报错最小修正 Prompt

### 3.2 RAG 与异构检索层
- [ ] **Qdrant**：集合创建、余弦相似度检索、一实体多向量点拆点策略、Payload 实体还原
- [ ] **Elasticsearch 8 + IK 分词**：Mapping 设计、Bulk 批量写入、基于 `min_score` 的中文枚举值检索
- [ ] **TEI (`text-embeddings-inference`) + `BAAI/bge-large-zh-v1.5`**：本地私有化 Embedding 服务与分批向量化
- [ ] **Jieba TF-IDF**：基于词性白名单的中文关键词抽取

### 3.3 Python 异步后端工程层
- [ ] **FastAPI + SSE**：`StreamingResponse`、SSE 协议格式（`data: ...\n\n`）、`lifespan` 资源管理、`Depends` 递归依赖注入、HTTP 中间件
- [ ] **SQLAlchemy 2.0 异步 ORM (`asyncmy`)**：双数据源管理（`meta` + `dw`）、事务控制、Entity / ORM Model / Mapper 分层
- [ ] **工程基础**：`uv` 依赖管理、`OmegaConf` + `dataclass` 配置管理、`Loguru` + `ContextVar`（并发 `request_id` 日志追踪）、`Docker Compose`

### 3.4 全栈流式交互层
- [ ] **React 19 + TypeScript + Vite + Tailwind CSS**：原生 `fetch` + `ReadableStream` 解析 SSE、`AbortController` 中断请求、SVG 执行流程图实时状态渲染

---

## 4. 源码审阅发现的已知问题（学完基础后可直接练手修复）

### 4.1 Bug 与配置缺陷
- [ ] **AOV 指标配置错误**：`conf/meta_config.yaml`（L172-176）中 `AOV` 的 `relevant_columns` 配成了 `fact_order.order_quantity`，应改为 `fact_order.order_amount`。
- [ ] **元数据构建非幂等**：
  - `app/repositories/mysql/meta/meta_mysql_repository.py` 使用 `session.add_all()`（纯 INSERT），重复执行构建脚本会主键冲突，应改为 upsert / `merge`。
  - `app/services/meta_knowledge_service.py` 给 Qdrant point 生成随机 `uuid.uuid4()`，重跑会导致向量点重复，应改为基于内容/业务键的确定性 UUID（如 `uuid5`）。
- [ ] **配置项未生效**：`conf/app_config.yaml` 定义了 `es.index_name: data_agent`，但 `app/repositories/es/value_es_repository.py` 硬编码了 `index_name = "value_index"`。
- [ ] **空值与输出格式防御缺失**：
  - `app/agent/nodes/merge_retrieved_info.py` 未对 `get_column_info_by_id()` 返回 `None` 做判空；
  - `app/agent/nodes/generate_sql.py` / `correct_sql.py` 直接用 `StrOutputParser()`，缺少清洗 ```` ```sql ```` 代码块的兜底逻辑；
  - `app/agent/nodes/filter_table.py` 原地修改了 `state["table_infos"]` 中的 `table_info["columns"]`。
- [ ] **中间件上下文清理**：`main.py` 中 `request_id_ctx_var.set(request_id)` 未保存 token 并在 `finally` 中 `reset(token)`。

### 4.2 安全与性能隐患
- [ ] **SQL 只读硬隔离缺失（高危）**：MySQL 8.0 支持 `EXPLAIN DELETE/UPDATE/INSERT`，且 `docker/mysql/dw.sql` 给 `didilili` 授予了 `ALL PRIVILEGES`；仅靠 Prompt 约束不安全，需换用只读 DB 账号 + `sqlglot` AST 只读/单语句校验。
- [ ] **缺少 `LIMIT` 与查询超时控制**：防止大表全表扫描拖垮数仓和前端。
- [ ] **串行 IO 与 N+1 查询**：
  - `recall_column.py` / `recall_metric.py` / `recall_value.py` 中 `for keyword in keywords: await ...` 逐个串行请求，应改为批量 `aembed_documents` + `asyncio.gather`；
  - `merge_retrieved_info.py` 存在按 ID 循环查 MySQL 的 N+1 查询，应改为批量 `IN` 查询；
  - `app/prompt/prompt_loader.py` 每次调用都同步读盘，应加 `@lru_cache`。

---

## 5. 对标“AI Agent 开发岗位”的能力缺口与二开升级路线

> 本项目当前本质是**确定性 Workflow（固定 DAG 流水线）**，距离真实企业 Agent 开发岗位考察点还缺以下 6 大板块，建议学完基础后基于本仓库逐步二开补齐。

### 5.1 阶段一：Workflow → 真正的自主 Agent 升级
- [ ] **真自反思循环**：将 `correct_sql -> run_sql` 改为 `correct_sql -> validate_sql`（引入 `retry_count` 上限，例如最多重试 3 次），同时捕获 `run_sql` 运行时异常回环修正。
- [ ] **Tool Calling / ReAct / 意图路由**：增加意图识别路由节点，区分“简单问数 / 闲聊拒答 / 歧义澄清 / 复杂多步分析”；实践原生的 Function Calling / ReAct 循环。
- [ ] **Multi-Agent 协作（进阶）**：拆分为 Supervisor + 问数子 Agent + 分析绘图子 Agent（配合 Python 沙箱执行归因分析与图表生成）。

### 5.2 阶段二：会话记忆与人机协同（Memory & HITL）
- [ ] **短期记忆与持久化**：接入 LangGraph `Checkpointer`（PostgresSaver / RedisSaver），基于 `thread_id` 支持多轮追问改写（如“那华南区呢？”）与断点续跑。
- [ ] **Human-in-the-Loop（HITL）**：使用 LangGraph `interrupt()`，在口径歧义或高成本 SQL 执行前暂停，等待用户确认/补充后再继续。
- [ ] **长期记忆（经验飞轮）**：将人工验证通过的「问题 → 正确 SQL」沉淀为 Few-shot 样例库，查询时动态检索相似 SQL 注入 Prompt。

### 5.3 阶段三：评测体系与可观测性（Evals & LLMOps —— 面试高频）
- [ ] **接入 Tracing 平台**：集成开源 **Langfuse**（或 LangSmith / OpenTelemetry），追踪每次请求的节点耗时、Prompt/Completion、Token 消耗与单次成本。
- [ ] **构建自动化评测集（Golden Dataset）**：构造 30~50 条覆盖单表、多表 JOIN、聚合排序、时间计算、指标口径、歧义问题的测试集，量化以下指标：
  - Schema Linking 召回率（Recall@K）
  - SQL 语法通过率
  - **Execution Accuracy（执行结果准确率）**
  - P95 端到端延迟 & 平均 Token 成本
- [ ] **LLM-as-a-Judge**：探索使用 Ragas / DeepEval 或自定义评测脚本进行回归测试。

### 5.4 阶段四：性能、安全与工具生态（生产化加分项）
- [ ] **结构化输出与成本优化**：用 `with_structured_output`（JSON Schema 强约束）替代 `JsonOutputParser`；实践**大小模型路由**（轻量模型扩词/过滤，旗舰模型写 SQL）与**语义缓存（Semantic Cache）**。
- [ ] **RAG 进阶**：在检索层引入 **RRF 混合融合排序** 与 **Rerank（如 `bge-reranker`）**，评估召回精度提升。
- [ ] **安全护栏（Guardrails）**：`sqlglot` AST 只读校验 + 自动补 `LIMIT` + 防 Prompt 注入 + 行/列级数据权限过滤。
- [ ] **MCP 协议实践**：将数仓元数据检索和 SQL 执行封装为标准 **MCP Server**，让 Agent 通过 MCP 协议动态发现并调用工具。
- [ ] **前端体验补齐**：在 SSE 结果中透出最终生成的 SQL（便于业务核对口径）+ LLM 生成的自然语言结论解读。

---

## 6. 后续学习与实验记录（待补充）

### 6.1 基础章节学习进度
- [ ] 第 03~06 章：环境、配置、Qdrant/ES、MySQL/Embedding/日志
- [ ] 第 07~09 章：元数据知识库构建与索引
- [ ] 第 10~14 章：LangGraph 工作流、多路召回、过滤、SQL 生成校验闭环
- [ ] 第 15~17 章：FastAPI SSE、依赖注入、前后端联调

### 6.2 优化前后评测对比记录（后续填数据）

| 版本 / 改造内容 | 召回率 (Recall) | 执行准确率 (EX) | P95 延迟 | 平均 Token / 次 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline（原版 main） | - | - | - | - | |
| 改造 1：并发召回 + 批量 Embedding | - | - | - | - | |
| 改造 2：真闭环重试 + `sqlglot` 校验 | - | - | - | - | |
| 改造 3：大小模型路由 + Few-shot 记忆 | - | - | - | - | |

### 6.3 个人踩坑与思考随记
- （学完基础后在此补充）
