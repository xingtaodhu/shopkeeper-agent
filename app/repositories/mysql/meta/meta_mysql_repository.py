"""
元数据库 MySQL 仓储

这一层对应文档里的 Meta Repository，负责接收业务实体并落到 Meta MySQL
Repository 自身只关心“如何写入”，而“哪些写操作要放在同一笔事务里”，由 Service 层统一决定

表 字段 指标和字段指标关系都会先以业务实体流转，再在这里统一转成 ORM 模型
问数链路运行时也会从这里读取元数据，用来把召回到的 id 补齐成完整实体
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.entities.column_info import ColumnInfo
from app.entities.column_metric import ColumnMetric
from app.entities.metric_info import MetricInfo
from app.entities.table_info import TableInfo
from app.models.column_info import ColumnInfoMySQL
from app.models.metric_info import MetricInfoMySQL
from app.models.table_info import TableInfoMySQL
from app.repositories.mysql.meta.mappers.column_info_mapper import ColumnInfoMapper
from app.repositories.mysql.meta.mappers.column_metric_mapper import ColumnMetricMapper
from app.repositories.mysql.meta.mappers.metric_info_mapper import MetricInfoMapper
from app.repositories.mysql.meta.mappers.table_info_mapper import TableInfoMapper


class MetaMySQLRepository:
    """负责把元数据业务实体持久化到 Meta MySQL"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def save_table_infos(self, table_infos: list[TableInfo]):
        """批量保存或更新表元数据。输入仍然是业务实体，而不是 ORM 模型"""
        for table_info in table_infos:
            await self.session.merge(TableInfoMapper.to_model(table_info))

    async def save_column_infos(self, column_infos: list[ColumnInfo]):
        """批量保存或更新字段元数据。实体到模型的转换统一通过 Mapper 完成"""
        for column_info in column_infos:
            await self.session.merge(ColumnInfoMapper.to_model(column_info))

    async def save_metric_infos(self, metric_infos: list[MetricInfo]):
        """批量保存或更新指标元数据。指标本身和字段关联关系分开写入"""
        for metric_info in metric_infos:
            await self.session.merge(MetricInfoMapper.to_model(metric_info))

    async def save_column_metrics(self, column_metrics: list[ColumnMetric]):
        """批量保存或更新字段与指标的关联关系"""
        for column_metric in column_metrics:
            await self.session.merge(ColumnMetricMapper.to_model(column_metric))

    async def get_column_info_by_id(self, id: str) -> ColumnInfo | None:
        """按字段 id 查询字段元数据，供召回信息合并阶段补齐字段上下文"""

        column_info: ColumnInfoMySQL | None = await self.session.get(
            ColumnInfoMySQL, id
        )
        if column_info:
            return ColumnInfoMapper.to_entity(column_info)
        else:
            return None

    async def get_table_info_by_id(self, id: str) -> TableInfo | None:
        """按表 id 查询表元数据，最终组装成提示词里的表结构信息"""

        table_info: TableInfoMySQL | None = await self.session.get(TableInfoMySQL, id)
        if table_info:
            return TableInfoMapper.to_entity(table_info)
        else:
            return None

    async def get_key_columns_by_table_id(self, table_id: str) -> list[ColumnInfo]:
        """查询指定表的主外键字段，避免 Join 关键字段被向量召回漏掉"""

        # 主外键字段用于后续生成 join 条件，不能完全依赖向量召回命中
        # 这里走 ORM 查询而不是裸 SQL：column_info 的 examples / alias 是 JSON 列，
        # 只有带上 ORM 列类型信息，SQLAlchemy 才会把 JSON 字符串反序列化成 list，
        # 和 get_column_info_by_id() 保持一致的返回值形态
        stmt = select(ColumnInfoMySQL).where(
            ColumnInfoMySQL.table_id == table_id,
            ColumnInfoMySQL.role.in_(("primary_key", "foreign_key")),
        )
        result = await self.session.scalars(stmt)
        return [ColumnInfoMapper.to_entity(model) for model in result.all()]

    async def get_capability_summary(self) -> dict:
        """获取轻量级数仓能力摘要（可用表、字段与指标清单），用于意图识别与能力引导"""
        table_models = (await self.session.scalars(select(TableInfoMySQL))).all()
        column_models = (await self.session.scalars(select(ColumnInfoMySQL))).all()
        metric_models = (await self.session.scalars(select(MetricInfoMySQL))).all()

        columns_by_table: dict[str, list[str]] = {}
        for col in column_models:
            if col.table_id and col.name:
                columns_by_table.setdefault(col.table_id, []).append(col.name)

        tables = [
            {
                "name": t.name,
                "role": t.role,
                "description": t.description,
                "columns": columns_by_table.get(t.id, []),
            }
            for t in table_models
        ]
        metrics = [
            {
                "name": m.name,
                "description": m.description,
                "alias": m.alias or [],
            }
            for m in metric_models
        ]
        return {
            "tables": tables,
            "metrics": metrics,
            "sample_queries": [
                "统计华北地区的销售总额",
                "查询各商品品类的销量和销售额",
                "按会员等级统计订单数和销售额",
            ],
        }
