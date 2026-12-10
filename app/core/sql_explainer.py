"""
确定性 SQL 口径与风险预警抽取器（运营基础信任层）

基于 sqlglot AST（dialect="mysql"）与元数据定义，纯代码确定性生成：
1. LogicCard：指标认证状态、时间范围、实际生效筛选条件、分组排序与来源表
2. ColumnMeta：中文列名映射与数值格式化类型（currency/percent/integer/number/text）
3. ResultWarning：四类主动风险预警（TRUNCATED / EMPTY / HIGH_NULL / FILTER_GAP）

严禁照搬用户问题中的未生效条件，确保口径卡片 100% 忠实于真实执行的 SQL。
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

import sqlglot
from sqlglot import exp

from app.conf.app_config import app_config

_TIME_COLUMN_NAMES = {"date_id", "year", "quarter", "month", "day", "order_date"}
_YEAR_RE = re.compile(r"(20\d{2})\s*年?")
_QUARTER_RE = re.compile(r"(?:第([一二三四1234])季度|Q([1-4]))", re.IGNORECASE)
_MONTH_RE = re.compile(r"(\d{1,2})\s*月")
_QUARTER_CN_MAP = {"一": "Q1", "二": "Q2", "三": "Q3", "四": "Q4"}


class LogicCard(TypedDict):
    metrics: list[dict[str, Any]]
    time_range: str | None
    filters: list[str]
    dimensions: list[str]
    order_and_limit: str
    source_tables: list[str]


class ColumnMeta(TypedDict):
    key: str
    label: str
    format: str  # currency | percent | integer | number | text


class ResultWarning(TypedDict):
    level: str  # info | warning
    code: str  # TRUNCATED | EMPTY | HIGH_NULL | FILTER_GAP
    message: str


def _build_column_lookup(
    table_infos: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """建立列名 -> 元数据属性索引"""
    lookup: dict[str, dict[str, Any]] = {}
    for table in table_infos:
        for col in table.get("columns", []):
            name = col.get("name")
            if name:
                lookup[name.lower()] = col
    return lookup


def _human_col_label(col_name: str, col_lookup: dict[str, dict[str, Any]]) -> str:
    meta = col_lookup.get(col_name.lower())
    if not meta:
        return col_name
    aliases = meta.get("alias") or []
    if aliases:
        return str(aliases[0])
    desc = str(meta.get("description") or "").strip().rstrip("。")
    return desc[:16] if desc else col_name


def _infer_column_format(
    col_key: str,
    col_lookup: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> str:
    low = col_key.lower()
    if any(k in low for k in ("rate", "ratio", "pct", "percent", "占比", "率")):
        return "percent"
    if any(
        k in low
        for k in (
            "amount",
            "gmv",
            "aov",
            "sales",
            "revenue",
            "price",
            "额",
            "单价",
            "收入",
        )
    ):
        return "currency"
    if any(
        k in low for k in ("count", "cnt", "qty", "quantity", "订单数", "销量", "件数")
    ):
        return "integer"

    meta = col_lookup.get(low)
    if meta:
        col_type = str(meta.get("type") or "").lower()
        if "decimal" in col_type or "float" in col_type or "double" in col_type:
            return "currency" if meta.get("role") == "measure" else "number"
        if "int" in col_type and meta.get("role") == "measure":
            return "integer"

    # 根据样本值推断
    for row in rows[:10]:
        val = row.get(col_key)
        if val is None:
            continue
        if isinstance(val, bool):
            return "text"
        if isinstance(val, int):
            return "integer"
        if isinstance(val, float):
            return "number"
        break
    return "text"


def _split_and_predicates(node: exp.Expression) -> list[exp.Expression]:
    if isinstance(node, exp.And):
        return _split_and_predicates(node.left) + _split_and_predicates(node.right)
    if isinstance(node, exp.Paren):
        return _split_and_predicates(node.this)
    return [node]


def _extract_source_tables(stmt: exp.Expression) -> list[str]:
    cte_names = {
        cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name
    }
    tables: list[str] = []
    seen: set[str] = set()
    for tbl in stmt.find_all(exp.Table):
        name = (tbl.name or "").strip()
        if not name or name.lower() in cte_names:
            continue
        if name.lower() not in seen:
            seen.add(name.lower())
            tables.append(name)
    return tables


def _extract_metrics(
    stmt: exp.Expression,
    metric_infos: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    sql_cols = {c.name.lower() for c in stmt.find_all(exp.Column) if c.name}
    sql_aliases = {
        sel.alias.lower()
        for sel in stmt.find_all(exp.Alias)
        if getattr(sel, "alias", None)
    }

    metrics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in metric_infos:
        name = m.get("name")
        if not name or name in seen:
            continue
        rel_cols = [
            str(rc).split(".")[-1].lower()
            for rc in (m.get("relevant_columns") or [])
            if rc
        ]
        aliases = {name.lower(), *(str(a).lower() for a in (m.get("alias") or []))}
        # 仅当 SQL AST 实际引用了指标依赖列或别名时，才认定该指标在本次 SQL 中生效
        used_in_sql = bool(set(rel_cols) & sql_cols) or bool(aliases & sql_aliases)
        if metric_infos and rel_cols and not used_in_sql:
            continue
        seen.add(name)
        metrics.append(
            {
                "name": name,
                "certified": True,
                "definition": m.get("description") or "",
            }
        )

    if not metrics and isinstance(stmt, exp.Select):
        for sel in stmt.expressions:
            agg = sel.find(exp.AggFunc)
            if agg is not None:
                alias = sel.alias_or_name or agg.sql(dialect="mysql")
                if alias not in seen:
                    seen.add(alias)
                    metrics.append(
                        {
                            "name": alias,
                            "certified": False,
                            "definition": f"临时聚合计算：{agg.sql(dialect='mysql')}",
                        }
                    )
    return metrics


def _detect_filter_gap(
    *,
    query: str,
    where_sql_lower: str,
    retrieved_value_infos: list[Any],
) -> list[str]:
    """检测用户提问中的明确实体/时间约束是否未在真实 WHERE 中生效"""
    gaps: list[str] = []

    # 1. 高置信实体值（如地区名/品类/品牌/会员等级）出现在原提问中但未出现在 WHERE 中
    for val_info in retrieved_value_infos:
        val = (
            getattr(val_info, "value", None)
            if not isinstance(val_info, dict)
            else val_info.get("value")
        )
        if not val or len(str(val)) < 2:
            continue
        val_str = str(val)
        if val_str in query and val_str.lower() not in where_sql_lower:
            if val_str not in gaps:
                gaps.append(val_str)

    # 2. 明确年份 / 季度 / 月份出现在提问中但 WHERE 中未体现
    for year in _YEAR_RE.findall(query):
        if year not in where_sql_lower:
            gaps.append(f"{year}年")
    for q_cn, q_en in _QUARTER_RE.findall(query):
        q_norm = _QUARTER_CN_MAP.get(q_cn) or (f"Q{q_en}" if q_en else "")
        if (
            q_norm
            and q_norm.lower() not in where_sql_lower
            and q_norm[-1] not in where_sql_lower
        ):
            gaps.append(q_norm)
    for month in _MONTH_RE.findall(query):
        if month not in where_sql_lower and month.zfill(2) not in where_sql_lower:
            gaps.append(f"{month}月")

    return gaps


def extract_sql_facts(
    *,
    safe_sql: str,
    query: str,
    table_infos: list[dict[str, Any]],
    metric_infos: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    retrieved_value_infos: list[Any] | None = None,
    max_limit: int | None = None,
) -> tuple[LogicCard, list[ColumnMeta], list[ResultWarning]]:
    """从真实执行的 SQL AST 与元数据确定性抽取口径卡片、列元信息与四类主动预警"""

    col_lookup = _build_column_lookup(table_infos)
    effective_limit = int(max_limit or app_config.sql_security.max_limit or 1000)

    try:
        stmt = sqlglot.parse_one(safe_sql, read="mysql")
    except Exception:
        stmt = None

    source_tables = _extract_source_tables(stmt) if stmt is not None else []
    metrics = _extract_metrics(stmt, metric_infos) if stmt is not None else []

    filters: list[str] = []
    time_parts: list[str] = []
    where_sql_lower = ""
    dimensions: list[str] = []
    order_parts: list[str] = []
    limit_val: int | None = None

    if stmt is not None:
        where_clauses = list(stmt.find_all(exp.Where))
        if where_clauses:
            where_sql_lower = " ".join(
                w.this.sql(dialect="mysql").lower()
                for w in where_clauses
                if w.this is not None
            )
            for where_node in where_clauses:
                if where_node.this is None:
                    continue
                for pred in _split_and_predicates(where_node.this):
                    pred_sql = pred.sql(dialect="mysql")
                    pred_cols = {
                        c.name.lower() for c in pred.find_all(exp.Column) if c.name
                    }
                    if pred_cols & _TIME_COLUMN_NAMES:
                        if pred_sql not in time_parts:
                            time_parts.append(pred_sql)
                    elif pred_sql not in filters:
                        filters.append(pred_sql)

        group_node = stmt.args.get("group")
        if group_node is not None:
            for g_expr in group_node.expressions:
                if isinstance(g_expr, exp.Column) and g_expr.name:
                    dimensions.append(_human_col_label(g_expr.name, col_lookup))
                else:
                    dimensions.append(g_expr.sql(dialect="mysql"))

        order_node = stmt.args.get("order")
        if order_node is not None:
            for ord_expr in order_node.expressions:
                direction = "降序" if ord_expr.args.get("desc") else "升序"
                inner = ord_expr.this
                label = (
                    _human_col_label(inner.name, col_lookup)
                    if isinstance(inner, exp.Column) and inner.name
                    else inner.sql(dialect="mysql")
                )
                order_parts.append(f"按 {label} {direction}")

        limit_node = stmt.args.get("limit")
        if limit_node is not None:
            lim_expr = limit_node.args.get("expression")
            if isinstance(lim_expr, exp.Literal) and lim_expr.is_int:
                limit_val = int(lim_expr.this)

    order_desc = "，".join(order_parts) if order_parts else "默认排序"
    limit_desc = (
        f"最多展示 {limit_val} 行"
        if limit_val is not None
        else f"上限 {effective_limit} 行"
    )
    order_and_limit = f"{order_desc}，{limit_desc}"

    logic_card: LogicCard = {
        "metrics": metrics,
        "time_range": " AND ".join(time_parts) if time_parts else None,
        "filters": filters,
        "dimensions": dimensions,
        "order_and_limit": order_and_limit,
        "source_tables": source_tables,
    }

    # 构建列元信息（中文名映射 + 格式化类型）
    column_keys: list[str] = []
    if rows:
        for row in rows:
            for k in row.keys():
                if k not in column_keys:
                    column_keys.append(k)
    elif isinstance(stmt, exp.Select):
        for sel in stmt.expressions:
            key = sel.alias_or_name
            if key and key != "*" and key not in column_keys:
                column_keys.append(key)

    column_meta: list[ColumnMeta] = [
        {
            "key": k,
            "label": _human_col_label(k, col_lookup),
            "format": _infer_column_format(k, col_lookup, rows),
        }
        for k in column_keys
    ]

    # 四类主动风险预警（确定性规则）
    warnings: list[ResultWarning] = []
    if len(rows) >= effective_limit:
        warnings.append(
            {
                "level": "warning",
                "code": "TRUNCATED",
                "message": f"结果已达 {effective_limit} 行展示上限，部分明细可能未完全展示，建议缩小时间范围或增加筛选条件。",
            }
        )

    if len(rows) == 0:
        warnings.append(
            {
                "level": "info",
                "code": "EMPTY",
                "message": "当前条件下未查询到匹配记录，请检查筛选条件或时间范围是否过于严格。",
            }
        )
    else:
        high_null_cols: list[str] = []
        for col_m in column_meta:
            k = col_m["key"]
            null_cnt = sum(1 for r in rows if r.get(k) is None)
            if null_cnt / len(rows) > 0.20:
                high_null_cols.append(col_m["label"])
        if high_null_cols:
            warnings.append(
                {
                    "level": "warning",
                    "code": "HIGH_NULL",
                    "message": f"字段 {', '.join(high_null_cols)} 存在超过 20% 的空值，分析时请注意数据缺失边界。",
                }
            )

    gaps = _detect_filter_gap(
        query=query,
        where_sql_lower=where_sql_lower,
        retrieved_value_infos=retrieved_value_infos or [],
    )
    if gaps:
        warnings.append(
            {
                "level": "warning",
                "code": "FILTER_GAP",
                "message": f"提问中提到的条件（{', '.join(gaps)}）未在本次 SQL 筛选条件中生效，请核对查询口径卡片。",
            }
        )

    return logic_card, column_meta, warnings
