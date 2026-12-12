> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# moly_fisher_sync — 钼粉氢气还原四管炉费氏粒度微批梯度累积与批不变同步引擎

面向钼粉氢气还原四管推舟炉（T1–T4 炉管）的纯 Python 3.11 标准库模型训练与检查点账本系统。系统将四管炉舟皿推料批次转换为与微批划分、输入到达顺序及多管分片切分无关的费氏平均粒度（FSSS, μm）回归梯度更新与版本一致检查点。

## 本机快速验证与 CLI 探测

项目零第三方依赖，在任意 Python 3.11+ 环境直接运行测试与 CLI 诊断命令即可完成全链路验证：

```bash
# 运行全部单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 兼容 pytest 执行（可选）
pytest -q

# 端到端四管炉演示批次执行
PYTHONPATH=src python3 -m moly_fisher_sync demo

# 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m moly_fisher_sync bench --boats 600 --micro-size 8

# 数值稳定性、五态等价与异常工况回放校验
PYTHONPATH=src python3 -m moly_fisher_sync fault-replay

# 启动本机 HTTP 服务
PYTHONPATH=src python3 -m moly_fisher_sync serve --host 127.0.0.1 --port 18541 --db /tmp/moly_fisher_sync.sqlite3
```

## 系统模块与分层依赖

七个物理隔离的业务子包按单向无环拓扑组织，跨模块交互严格通过公开 `contracts` 与 `service` 接口完成：

- `boat_ingest`：四管炉舟皿推料批次接入、半开温区时间窗 `[start, end)` 边界裁剪、空舟与填充槽位掩码过滤及规范键微批打包。
- `hydro_scale`：工艺版本绑定的氢气露点/双温区炉温/料层厚度归一化、传感器哨兵隔离、极大极小量级（`1e120` / `1e-120`）安全缩放与零方差除零保护。
- `furnace_guard`：四管热电偶跳变与单管温飘异常隔离降权、物理边界校验及粗粒高氢露点长尾工况保留判定。
- `tube_reduce`：基于规范键排序与精确有理数累加的四管确定性归约及锚点平移二阶矩统计，保证单条、微批、合批、乱序与四管分片五态严格一致。
- `fisher_step`：工艺代次绑定的费氏粒度 Huber 加权回归微批梯度累积、换版强制清零累积缓冲与范数裁剪步进。
- `powder_ledger`：SQLite WAL 持久化账本，管理工艺规则版本、批次幂等回执、模型检查点乐观锁提交及迟到舟皿撤回回滚。
- `grain_audit`：更新前后费氏粒度残差对账、五态批不变对拍校验与线性复杂度吞吐/P95/内存基准测试。

## HTTP API 路由

服务基于标准库 `http.server.ThreadingHTTPServer` 监听 `8080` 端口，提供以下领域端点：

- `GET /healthz`：健康检查与当前活跃工艺版本、检查点锁版本状态。
- `GET /routes`：返回注册路由清单与协议说明。
- `POST /v1/furnace/recipes`：注册或切换还原工艺规则版本（含特征缩放基线与学习率配置）。
- `POST /v1/furnace/batches`：提交四管炉舟皿批次，执行批不变微批梯度累积并写入幂等回执与检查点。
- `GET /v1/furnace/snapshots`：按工艺版本或最新状态查询费氏粒度模型检查点与残差对账摘要。
- `POST /v1/furnace/rollback`：撤回指定迟到或受污染舟皿批次，由系统裁定撤回粒度（单/多管精准剥离 `tube_level` 或整批回退 `full_batch`），在隔离上下文中单遍洁净重放并原子重建一致检查点；支持 `scope`、`idempotency_key`，超时重试幂等并返回洁净跑法逐位等价的核对凭证。

## 可选容器化部署

如需在隔离容器中运行 HTTP 服务（默认映射宿主机 `18541` 端口至容器 `8080` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18541/healthz
```
