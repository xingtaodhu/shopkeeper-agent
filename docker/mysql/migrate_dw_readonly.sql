-- 存量 MySQL 数仓只读账号迁移脚本
-- 适用场景：本地 Docker mysql_data 卷已初始化过旧版 dw.sql（didilili 拥有 dw.* 全权限）
-- 执行方式：
--   docker exec -i mysql mysql -uroot -pdili123 < docker/mysql/migrate_dw_readonly.sql

SET NAMES utf8mb4;

CREATE USER IF NOT EXISTS 'dw_readonly'@'%' IDENTIFIED BY 'dw_ro_123';
REVOKE ALL PRIVILEGES, GRANT OPTION FROM 'dw_readonly'@'%';
GRANT SELECT ON dw.* TO 'dw_readonly'@'%';

-- 回收通用业务账号对数仓 dw 的写权限（不影响其在 meta.* 上的权限）
REVOKE ALL PRIVILEGES ON dw.* FROM 'didilili'@'%';

FLUSH PRIVILEGES;
