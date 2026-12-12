# 接口与数据契约规范（SPEC）

## 1. 领域实体与核心数据结构

### 1.1 舟皿推料记录（`BoatRecord`）
位于 `src/moly_fisher_sync/boat_ingest/contracts.py`：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `boat_id` | `str` | 舟皿全局唯一标识 |
| `tube_id` | `str` | 炉管编号，限定 `T1` / `T2` / `T3` / `T4` |
| `boat_seq` | `int` | 炉管内单调递增推舟序号 |
| `push_ts_ms` | `int` | 出炉/推料毫秒时间戳 |
| `window_id` | `str` | 所属烧结温区时间窗标识 |
| `recipe_version` | `str` | 还原工艺规则版本号（如 `r2026.1`） |
| `features` | `tuple[float \| None, ...]` | 6 维工艺特征：`zone1_temp_c`, `zone2_temp_c`, `hydrogen_dewpoint_c`, `bed_thickness_mm`, `push_interval_min`, `hydrogen_flow_nm3h` |
| `fisher_grain_um` | `float \| None` | 实测费氏平均粒度（μm） |
| `powder_mass_kg` | `float` | 装舟钼粉质量（kg），`<= 0` 视为空舟 |
| `is_empty_boat` | `bool` | 空舟标记 |
| `is_padding` | `bool` | 微批补齐填充槽位标记 |
| `sample_weight` | `float` | 基础样本权重（默认 `1.0`） |

规范排序键定义为：`(recipe_version, window_id, tube_id, boat_seq, boat_id)`。

### 1.2 时间窗与微批边界规则
- 烧结温区时间窗采用左闭右开 `[window_start_ms, window_end_ms)`，当 `push_ts_ms == window_end_ms` 时该舟皿归属下一时间窗。
- 空舟（`is_empty_boat=True` 或 `powder_mass_kg <= 0`）与填充槽位（`is_padding=True`）在接入后标记为 `active_mask=False`，不参与均值、方差、权重和及梯度累积。

### 1.3 特征缩放与哨兵隔离（`ScaledBoat`）
位于 `src/moly_fisher_sync/hydro_scale/contracts.py`：
- 哨兵集合默认包含 `None`、`NaN`、`±Inf` 及配置哨兵 `-999.0`、`-9999.0`、`99999.0`。
- 若通道标准差为 `0`（零方差），标准化值恒为 `0.0` 且 `zero_variance_mask` 对应位为 `True`。
- 极大/极小数值量级通道（如 `1e120` 或 `1e-120`）先执行最大绝对值无损重缩放，再计算离散度与标准化值，保证结果始终有限。

### 1.4 炉管防护裁决（`GuardDecision`）
位于 `src/moly_fisher_sync/furnace_guard/contracts.py`：
- `status` 取值：`accepted`、`coarse_high_dewpoint`、`downweighted`、`quarantined`。
- `effective_weight`：正常工况与粗粒高氢露点合法长尾保持原始权重；轻微温飘按配置软降权（`0.25`）；物理越界、目标值缺失或热电偶尖峰直接隔离（`0.0`）。

### 1.5 确定性归约与梯度步进（`ReducedMoments` / `ModelCheckpoint`）
- `ReducedMoments` 保存有效计数、精确有理数总权重、特征一阶均值、锚点平移二阶方差与确定性签名摘要。
- `ModelCheckpoint` 保存 `recipe_version`、`step_index`、`lock_version`、`weights`（长度 6）、`bias`、`accumulated_weight`、`batch_digest` 与时间戳。
- 五态等价契约：对同一批有效舟皿分别按单条、微批、整批、随机乱序与按四管分片执行，最终 `weights`、`bias`、`reduced_variance` 误差上限严格为 `0.0`（逐位一致）。

## 2. HTTP API 契约

所有请求与响应均采用 UTF-8 JSON（`Content-Type: application/json; charset=utf-8`）。

### 2.1 `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "moly_fisher_sync",
  "active_recipe_version": "r2026.1",
  "latest_lock_version": 1,
  "checkpoint_step": 1
}
```

### 2.2 `GET /routes`
返回 `200 OK`，列出全部 HTTP 路由、方法与用途。

### 2.3 `POST /v1/furnace/recipes`
注册或切换工艺规则版本，支持指定 `recipe_version`、`learning_rate`、`huber_delta`、`max_grad_norm`、`l2_regularization`、`initial_weights`、`initial_bias` 与 `feature_means`/`feature_stds`。返回 `201 Created`（首次注册）或 `200 OK`（已存在同配置幂等返回）。

### 2.4 `POST /v1/furnace/batches`
请求体：
```json
{
  "batch_id": "win-20261210-01",
  "recipe_version": "r2026.1",
  "window_id": "W01",
  "window_start_ms": 1700000000000,
  "window_end_ms": 1700001800000,
  "micro_batch_size": 4,
  "expected_lock_version": 0,
  "boats": []
}
```
错误码约定：
- `400 Bad Request`：字段缺失或类型错误。
- `409 Conflict`：同 `batch_id` 载荷冲突、乐观锁版本不匹配或未授权跨版本混用。

### 2.5 `GET /v1/furnace/snapshots`
支持查询参数 `?recipe_version=r2026.1&limit=10`，返回最新检查点与历史快照列表。

### 2.6 `POST /v1/furnace/rollback`
请求体包含 `batch_id`、`reason` 与可选 `expected_lock_version`、`scope`、`idempotency_key`：
- `scope`：`auto`（默认，由系统裁定）、`tube_level`（单/多管精准剥离）或 `full_batch`（整批回退）。
- `idempotency_key`：客户端超时重试键；同键重复请求返回首次撤回的原记录，不产生重复检查点。

标记目标批次撤回并原子重建一致检查点，返回撤回前后的检查点差异、撤回粒度裁决与核对凭证。撤回粒度裁定规则：
- **tube_level（精准剥离）**：当故障仅落在部分炉管（温飘 `drifted_tubes` 或隔离 `quarantined`）且仍存在健康同侪炉管时，仅将故障炉管的舟皿从目标批次中剔除，健康炉管的舟皿保留；其余幸存批次一律全量、原样重放（零连坐，且不改变跨管温飘基准）。
- **full_batch（整批回退）**：当全部在役炉管均涉故障、无健康同侪，或调用方显式要求时，整批撤销目标批次；幸存批次仍全量重放。

响应中的 `verification`（核对凭证）字段：
- `clean_run_equivalence`：重建检查点与隔离洁净重放结果在 `weights`、`bias`、`step_index`、`accumulated_weight` 上逐位一致的布尔判定。
- `clean_reference`：洁净重放的参照参数与幸存批次签名摘要 `survivor_digest`。
- `scope` / `affected_tubes`：实际执行的撤回粒度与受影响炉管。
- `replay_elapsed_ms`：单遍隔离重放耗时；`voucher_digest`：凭证内容 SHA-256 摘要；`verified`：四项等价判定全部为真。

撤回重试为幂等：对已撤回批次或相同 `idempotency_key` 的重复请求返回 `idempotency_replay=true` 与原始裁决/凭证，不抛 `409`、不重复写入。所有写请求（配方注册、批次提交、撤回）在进程内串行化，保证多配方并发提交互不干扰。

## 3. CLI 子命令契约

入口：`python3 -m moly_fisher_sync <subcommand>`
- `demo`：在内存 SQLite 上运行四管炉标准推舟批次、版本切换与残差对账，输出结构化 JSON。
- `bench --boats N --micro-size K`：生成 `N` 条四管炉合成舟皿并执行微批训练，使用 `tracemalloc` 统计峰值内存，输出 `throughput_boats_per_sec`、`p95_ms`、`peak_kb`。
- `fault-replay`：依次回放五态等价、大偏移量抵消、极大极小量级缩放、空舟/填充/哨兵掩码、工艺换版清空缓冲、长尾粗粒保留与迟到批次撤回回滚，输出每项断言结果与总状态。
- `serve --host H --port P --db PATH`：启动多线程 HTTP 服务。

## 4. 二期契约预留
- 响应结构中保留 `metadata` 字典扩展位，便于二期接入影子工艺灰度对比指标、自适应推舟微批大小建议与跨班次核对摘要，且不破坏现有字段兼容性。
