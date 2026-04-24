# 磁盘空间监控器规划

> 更新时间：2026-04-01
> 目标：在数据下载、curation、预计算和训练期间，持续监控磁盘占用，避免单盘写满导致训练中断、数据损坏或 checkpoint 丢失。

## 1. 需求定义
- 监控对象必须覆盖：
  - 根分区 `/`
  - 数据根目录 `/home/user/dataset/pjwam`
  - 运行产物根目录 `/home/user/runs/pjwam`
  - 临时目录 `/tmp`
- 监控内容必须覆盖：
  - 分区剩余空间
  - 目录级占用
  - checkpoint 增长速度
  - 预处理缓存增长速度
  - 最近 24 小时增量
- 监控器必须在以下流程中可用：
  - 数据下载
  - parquet/manifest curation
  - 点云与 flow 预计算
  - 模型训练与评测

## 2. 功能边界
- v1 先做轻量本地版，不依赖外部监控服务。
- 以脚本和本地日志为主，后续如有需要再接 Prometheus/Grafana。
- 监控器不负责自动删除数据，只负责告警、记录和给出回收建议。

## 3. 核心指标
- 分区级：
  - `total_gb`
  - `used_gb`
  - `free_gb`
  - `used_pct`
- 目录级：
  - `dataset_raw_gb`
  - `dataset_cache_gb`
  - `dataset_curated_gb`
  - `dataset_geom_gb`
  - `runs_ckpt_gb`
  - `runs_logs_gb`
- 变化率：
  - `delta_1h_gb`
  - `delta_24h_gb`
  - `ckpt_growth_per_hour`
- 风险指标：
  - `estimated_hours_to_full`
  - `num_checkpoints`
  - `largest_paths_topk`

## 4. 告警阈值
- 根分区剩余空间：
  - `< 250G`：黄色预警
  - `< 180G`：橙色预警
  - `< 120G`：红色告警
- checkpoint 目录：
  - `> 150G`：黄色预警
  - `> 200G`：橙色预警
- 几何资产目录：
  - `> 350G`：黄色预警
  - `> 450G`：橙色预警
- 任意目录 24 小时增长：
  - `> 80G/day`：提示人工检查

## 5. 输出形式
- 本地结构化日志：
  - `jsonl`，便于后续聚合分析
- 人类可读摘要：
  - `markdown` 或 `txt`
- 训练期间控制台摘要：
  - 每 `N` 分钟打印一次关键占用
- 可选告警：
  - 终端高亮
  - 写入 `wandb summary`
  - 发送本地桌面通知

## 6. 组件拆分
- `space_probe.py`
  - 采集 df/du/stat 信息
- `space_rules.py`
  - 实现阈值判断和风险估算
- `space_report.py`
  - 输出 jsonl 和 markdown 摘要
- `space_watch.sh`
  - 以守护进程或 cron 风格定时运行
- `space_hooks.py`
  - 供训练脚本、预处理脚本调用

## 7. 集成方式
- 数据下载前：
  - 先运行一次预估，确认下载后仍有足够余量
- 预处理前：
  - 估算当前任务会新增多少中间产物
- 训练时：
  - 每个 epoch 或每 `N` step 记录 checkpoint/log 增长
- 训练保存 checkpoint 前：
  - 检查是否会触发红色阈值
- 每日巡检：
  - 输出 top-k 大目录和增长最快目录

## 8. 需要记录的策略信息
- 当前保留策略：
  - 最近 `k=3` 个 checkpoint
  - 每阶段 `1-2` 个 best
- 当前项目预算：
  - 数据与预处理资产预算
  - 权重/optimizer states 预算
- 这些策略要和监控报告一起写入，避免“有告警但不知道依据是什么”。

## 9. v1 验收标准
- 能在不依赖外部服务的情况下持续记录空间变化
- 能识别目录级异常膨胀
- 能在 checkpoint 保存前给出红色告警
- 能输出一份每日空间摘要

## 10. 后续扩展
- 与训练框架联动，在空间不足时自动降级 checkpoint 保留策略
- 与对象存储联动，自动归档老 checkpoint
- 接入 Grafana 或轻量 Web UI
