-- 增量迁移脚本：在已有 meta 库中创建多轮会话与 LangGraph 检查点持久化表
USE meta;

CREATE TABLE IF NOT EXISTS conversations
(
    thread_id   VARCHAR(64) PRIMARY KEY COMMENT '会话唯一标识',
    user_id     VARCHAR(64)  NOT NULL DEFAULT 'anonymous' COMMENT '用户标识(来自X-User-Id)',
    title       VARCHAR(120) NOT NULL DEFAULT '新会话' COMMENT '会话标题',
    last_intent VARCHAR(32)  NULL COMMENT '最近一次意图',
    turn_count  INT          NOT NULL DEFAULT 0 COMMENT '有效轮次数',
    created_at  DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at  DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    INDEX idx_conv_user_updated (user_id, updated_at DESC)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS conversation_turns
(
    id                  BIGINT AUTO_INCREMENT PRIMARY KEY,
    thread_id           VARCHAR(64) NOT NULL,
    request_id          VARCHAR(64) NOT NULL,
    trace_id            VARCHAR(64) NOT NULL,
    turn_index          INT         NOT NULL,
    user_query          TEXT        NOT NULL COMMENT '用户本轮输入',
    rewritten_query     TEXT        NULL COMMENT '上下文改写后完整问句',
    intent              VARCHAR(32) NULL,
    status              VARCHAR(24) NOT NULL COMMENT 'running|clarifying|succeeded|rejected|answered|cancelled|error',
    final_sql           TEXT        NULL,
    logic_card_json     JSON        NULL COMMENT '查询口径卡片',
    summary_text        TEXT        NULL COMMENT '自然语言业务结论',
    result_preview_json JSON        NULL COMMENT '结果预览(截断前100行)与列元信息',
    steps_json          JSON        NULL COMMENT '执行进度与耗时',
    trace_json          JSON        NULL COMMENT '诊断摘要',
    feedback_score      TINYINT     NULL COMMENT '1点赞/0点踩',
    feedback_comment    VARCHAR(500) NULL,
    created_at          DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at          DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    UNIQUE KEY uk_thread_turn (thread_id, turn_index),
    INDEX idx_turn_request (request_id),
    INDEX idx_turn_trace (trace_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS langgraph_checkpoints
(
    thread_id            VARCHAR(64)  NOT NULL,
    checkpoint_ns        VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id        VARCHAR(64)  NOT NULL,
    parent_checkpoint_id VARCHAR(64)  NULL,
    type                 VARCHAR(32)  NULL,
    checkpoint           LONGBLOB     NOT NULL,
    metadata_type        VARCHAR(32)  NULL,
    metadata             LONGBLOB     NULL,
    created_at           DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;

CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes
(
    thread_id     VARCHAR(64)  NOT NULL,
    checkpoint_ns VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(64)  NOT NULL,
    task_id       VARCHAR(64)  NOT NULL,
    idx           INT          NOT NULL,
    channel       VARCHAR(128) NOT NULL,
    type          VARCHAR(32)  NULL,
    value         LONGBLOB     NOT NULL,
    task_path     VARCHAR(255) NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
) ENGINE = InnoDB DEFAULT CHARSET = utf8mb4;
