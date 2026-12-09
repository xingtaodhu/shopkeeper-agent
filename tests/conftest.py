"""Pytest 全局测试环境兜底配置"""

import os

os.environ.setdefault("EMBEDDING_API_KEY", "test-embedding-key")
os.environ.setdefault("LLM_API_KEY", "test-llm-key")
os.environ.setdefault("LANGFUSE_HOST", "http://localhost:3000")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "")
os.environ.setdefault("LANGFUSE_TRACE_URL_BASE", "")
