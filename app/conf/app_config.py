"""
应用主配置

定义 conf/app_config.yaml 在程序中的结构化配置对象
项目启动后会在这里一次性完成配置文件加载和类型化转换，其他模块只需要导入 app_config
就可以按属性方式读取日志 MySQL Qdrant Embedding Elasticsearch 和 LLM 配置
"""

from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from omegaconf import OmegaConf


@dataclass
class File:
    """文件日志配置"""

    enable: bool
    level: str
    path: str
    rotation: str
    retention: str
    format: str = "jsonl"


@dataclass
class Console:
    """控制台日志配置"""

    enable: bool
    level: str
    format: str = "text"


@dataclass
class LoggingConfig:
    """日志总配置"""

    file: File
    console: Console


@dataclass
class DBConfig:
    """MySQL 连接配置"""

    host: str
    port: int
    user: str
    password: str
    database: str


@dataclass
class QdrantConfig:
    """Qdrant 连接与向量维度配置"""

    host: str
    port: int
    embedding_size: int


@dataclass
class EmbeddingConfig:
    """Embedding 服务配置"""

    model: str
    api_key: str
    base_url: str
    batch_size: int = 16
    max_concurrency: int = 8
    timeout_sec: float = 15.0


@dataclass
class ESConfig:
    """Elasticsearch 配置"""

    host: str
    port: int
    index_name: str


@dataclass
class LLMTimeoutConfig:
    """大模型分档单次调用超时配置"""

    fast: float = 15.0
    strong: float = 35.0


@dataclass
class CircuitBreakerConfig:
    """大模型熔断器配置"""

    failure_threshold: int = 5
    recovery_timeout_sec: float = 30.0


@dataclass
class LLMProviderConfig:
    """单个大模型提供商配置"""

    name: str = "primary"
    enabled: bool = True
    base_url: str = ""
    api_key: str = ""
    fast_model: str = "deepseek-chat"
    strong_model: str = "deepseek-chat"
    timeout_sec: LLMTimeoutConfig = field(default_factory=LLMTimeoutConfig)
    max_retries: int = 2
    structured_output_mode: str | None = None
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)


@dataclass
class LLMConfig:
    """大模型调用配置"""

    model_name: str
    api_key: str
    base_url: str
    default_tier: str = "fast"
    max_concurrency: int = 12
    request_deadline_sec: float = 90.0
    structured_output_mode: str = "json_mode"
    providers: list[LLMProviderConfig] = field(default_factory=list)


@dataclass
class SQLSecurityConfig:
    """SQL 安全护栏与防打爆配置"""

    max_limit: int = 1000
    max_offset: int = 10000
    execution_timeout_ms: int = 10000
    max_explain_rows: int = 100000
    max_explain_join_rows: int = 1000000
    full_scan_row_threshold: int = 50000
    max_sql_retries: int = 2
    enforce_table_whitelist: bool = True
    allowed_tables: list[str] = field(default_factory=list)


@dataclass
class CheckpointerConfig:
    """LangGraph 检查点持久化配置"""

    backend: str = "memory"
    sqlite_path: str = "data/checkpoints.sqlite"


@dataclass
class IntentConfig:
    """意图识别与澄清配置"""

    max_clarification_rounds: int = 2
    capability_summary_ttl_seconds: int = 300


@dataclass
class LangfuseConfig:
    """Langfuse 追踪配置"""

    enabled: bool = False
    host: str = "http://localhost:3000"
    public_key: str = ""
    secret_key: str = ""
    sample_rate: float = 1.0
    trace_url_base: str = ""
    prompt_management_enabled: bool = True
    prompt_label: str = "production"
    prompt_cache_ttl_seconds: int = 60
    prompt_auto_sync: bool = True


@dataclass
class ObservabilityConfig:
    """可观测性总配置"""

    langfuse: LangfuseConfig = field(default_factory=LangfuseConfig)
    log_max_text_length: int = 1000
    redact_sql_results: bool = True


@dataclass
class AppConfig:
    """项目级总配置入口"""

    logging: LoggingConfig
    db_meta: DBConfig
    db_dw: DBConfig
    qdrant: QdrantConfig
    embedding: EmbeddingConfig
    es: ESConfig
    llm: LLMConfig
    sql_security: SQLSecurityConfig = field(default_factory=SQLSecurityConfig)
    checkpointer: CheckpointerConfig = field(default_factory=CheckpointerConfig)
    intent: IntentConfig = field(default_factory=IntentConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)


# 从当前文件位置回到项目根目录，再定位到 conf/app_config.yaml
project_root = Path(__file__).parents[2]
config_file = project_root / "conf" / "app_config.yaml"

# 先读取本地 .env，让 YAML 中的 ${oc.env:...} 可以解析到敏感配置
load_dotenv(project_root / ".env")

# 读取 YAML 配置内容
context = OmegaConf.load(config_file)

# 根据 AppConfig 生成结构化配置 schema
schema = OmegaConf.structured(AppConfig)

# 把配置结构和配置值合并，再转换成可以直接按属性访问的对象
app_config: AppConfig = OmegaConf.to_object(OmegaConf.merge(schema, context))

if __name__ == "__main__":
    # 简单测试：验证配置是否能正常读取
    print(app_config.es.host)
