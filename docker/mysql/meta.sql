SET NAMES utf8mb4;
CREATE DATABASE meta DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;
GRANT ALL PRIVILEGES ON meta.* TO 'didilili'@'%';

USE meta;

DROP TABLE IF EXISTS table_info;
CREATE TABLE table_info
(
    id          VARCHAR(64) PRIMARY KEY COMMENT '表编号',
    name        VARCHAR(128) COMMENT '表名称',
    role        VARCHAR(32) COMMENT '表类型(fact/dim)',
    description TEXT COMMENT '表描述'
);



DROP TABLE IF EXISTS column_info;
CREATE TABLE column_info
(
    id          VARCHAR(64) PRIMARY KEY COMMENT '列编号',
    name        VARCHAR(128) COMMENT '列名称',
    type        VARCHAR(64) COMMENT '数据类型',
    role        VARCHAR(32) COMMENT '列类型(primary_key,foreign_key,measure,dimension)',
    examples    JSON COMMENT '数据示例',
    description TEXT COMMENT '列描述',
    alias       JSON COMMENT '列别名',
    table_id    VARCHAR(64) COMMENT '所属表编号'
);

DROP TABLE IF EXISTS metric_info;
CREATE TABLE metric_info
(
    id               VARCHAR(64) PRIMARY KEY COMMENT '指标编码',
    name             VARCHAR(128) COMMENT '指标名称',
    description      TEXT COMMENT '指标描述',
    relevant_columns JSON COMMENT '关联的列',
    alias            JSON COMMENT '指标别名'
);


DROP TABLE IF EXISTS column_metric;
CREATE TABLE column_metric
(
    column_id VARCHAR(64) COMMENT '列编号',
    metric_id VARCHAR(64) COMMENT '指标编号',
    PRIMARY KEY (column_id, metric_id)
);


-- 1. 业务会话主表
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

-- 2. 会话轮次明细表（支撑刷新恢复、侧边栏回看与多轮上下文构建）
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

-- 3. LangGraph Checkpointer 持久化表（负责 HITL 澄清断点恢复）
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
