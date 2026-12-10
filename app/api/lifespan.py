"""
FastAPI 应用生命周期管理

负责在服务启动时初始化外部客户端，在服务关闭时释放连接资源。
这些客户端是应用级资源，适合在 lifespan 中创建一次并复用，而不是每个请求
重复初始化。
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.clients.embedding_client_manager import embedding_client_manager
from app.clients.es_client_manager import es_client_manager
from app.clients.mysql_client_manager import (
    dw_mysql_client_manager,
    meta_mysql_client_manager,
)
from app.clients.qdrant_client_manager import qdrant_client_manager
from app.conf.app_config import app_config
from app.core.log import logger
from app.core.observability import get_default_observability_sink
from app.prompt.prompt_loader import sync_local_prompts_to_langfuse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理应用启动和关闭两个阶段的外部资源"""

    # 启动阶段：先建立各类外部服务客户端，后续依赖函数会从 manager 中取已初始化对象
    qdrant_client_manager.init()
    embedding_client_manager.init()
    es_client_manager.init()
    meta_mysql_client_manager.init()
    dw_mysql_client_manager.init()

    # 若开启 Langfuse Prompt Management 自动同步，启动时后台幂等补齐（失败静默降级不阻塞启动）
    lf_cfg = app_config.observability.langfuse
    if (
        lf_cfg.enabled
        and lf_cfg.prompt_management_enabled
        and lf_cfg.prompt_auto_sync
        and get_default_observability_sink().is_enabled()
    ):
        try:
            summary = await asyncio.to_thread(sync_local_prompts_to_langfuse)
            logger.info(
                "Langfuse Prompt 自动同步完成: "
                f"updated={len(summary['created_or_updated'])}, "
                f"skipped={len(summary['skipped'])}, failed={len(summary['failed'])}"
            )
        except Exception as exc:
            logger.warning(f"启动时同步 Prompt 到 Langfuse 失败（已静默降级）: {exc}")

    # yield 之前是启动逻辑，yield 之后是关闭逻辑；中间阶段由 FastAPI 正常处理请求
    yield

    # 关闭阶段：按应用级资源统一释放连接，避免进程退出前留下未关闭的网络连接
    await qdrant_client_manager.close()
    await es_client_manager.close()
    await meta_mysql_client_manager.close()
    await dw_mysql_client_manager.close()
