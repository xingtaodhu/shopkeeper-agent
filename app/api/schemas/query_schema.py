"""
问数接口请求体定义

集中声明 API 层输入输出的数据结构，让路由函数只处理业务流程，
字段校验和 OpenAPI 文档生成交给 Pydantic 与 FastAPI 完成。
"""

from typing import Literal

from pydantic import BaseModel, Field


class QuerySchema(BaseModel):
    """`/api/query` 请求体，承载用户输入的自然语言问题或澄清回复"""

    query: str
    thread_id: str | None = None
    is_clarification_reply: bool = False


class FeedbackSchema(BaseModel):
    """`/api/feedback` 请求体，承载用户对单次问数回答的 👍/👎 反馈"""

    trace_id: str = Field(min_length=1)
    score: Literal[0, 1]
    comment: str | None = Field(default=None, max_length=500)
    thread_id: str | None = None
    request_id: str | None = None
