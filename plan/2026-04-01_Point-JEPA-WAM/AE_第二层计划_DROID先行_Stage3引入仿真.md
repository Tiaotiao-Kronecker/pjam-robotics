# 第二层计划（实现执行）- DROID 先行，Stage 3 引入仿真

> 更新时间：2026-04-01

## 1. 数据总策略
- 主数据源：DROID。
- Bridge V2 不进入主训练路径，原因是缺少可靠外参，无法稳定支撑 3D 几何监督。
- 首选 PointWorld 处理版 DROID；若短期不可获得，则按 PointWorld 的思路复刻 DROID 子集 curation。
- 仿真数据不在最初阶段接入，放到 Stage 3 做 real+sim 混合验证。
- 本机磁盘约束要求 v1 不采用“全量下载 DROID / 全量本地复刻 PointWorld pipeline”的路线，只允许流式、子集或单版本预处理。
- 本机还需要为模型权重、checkpoint、optimizer states 和可视化产物预留专门空间，因此数据与预处理资产不能无限膨胀。

## 2. 数据格式与产物
- 使用 `Parquet + 索引文件` 作为 v1 主格式，优先保证数据审计、过滤和调试效率。
- 每个样本窗口保留以下字段：
  `obs`: `rgb_path`, `depth_path(optional)`, `pcd_path(optional)`, `timestamp`, `camera_id`
  `state`: `ee_pose`, `gripper`, `joint(optional)`
  `action`: `action_raw`, `action_canonical(7D)`, `action_pf_token_path(optional)`
  `quality`: `depth_score`, `extrinsics_score`, `quality_mask`
  `meta`: `task_id`, `scene_id`, `episode_id`, `source`
- 数据切分按 `scene_id + object_id` 去重，固定 3 套 seed split。

## 3. Curation 流程
- 时间对齐：统一 image、action、state 的时间戳，剔除超阈值错位样本。
- 标定统一：整理相机内参和外参格式。
- 深度与外参修正：优先复用 PointWorld 风格流程提升质量。
- 点云生成：针对核心子集离线预计算点云，优先保证训练稳定与复现。
- 质量过滤：保留 `depth_score`、`extrinsics_score` 和总 `quality_mask`。
- 窗口切片：生成固定长度窗口，用于训练 `T` 帧序列模型。
- split 固化：生成 train/val/test manifest 和窗口索引。

## 4. Dataloader 设计
- 必须自定义 dataloader，原因是要同时读取图像、点云、动作和质量掩码。
- 分层结构：
  `Dataset`：按索引读取窗口，不负责业务逻辑。
  `Transform`：图像处理、点云采样、动作归一化、质量 mask 构造。
  `Sampler`：按 task、scene、quality 进行均衡采样。
- batch 最小契约：
  `frames [B,T,C,H,W]`
  `pcd [B,T,N,3]`
  `action_canonical [B,T,7]`
  `action_pf_token [B,T,K,D]`
  `quality_mask [B,T]`
  `meta`

## 5. 网络结构
- `Encoder E`: `obs -> z_t`
- `Action Tokenizer A_pf`: `action_canonical -> a_t^pf`
- `Predictor P`: `(z_t, a_t^pf) -> z_{t+1}`
- `Flow Head F`: `z_{t+1} -> world_flow`
- `Planner C`: latent-space MPC/CEM
- 架构定位：
  JEPA 负责主干表征预测。
  PointWorld 风格几何信息作为辅助监督和动作语义来源。
  DreamZero 风格闭环控制作为最终使用方式，而不是训练主目标。

## 6. 三阶段训练
- Stage 1：DROID-only，训练 `E + P`，主目标是稳定 latent dynamics。
- Stage 2：DROID-only，加入 `A_pf`，验证 action-conditioned prediction 是否有效。
- Stage 3：DROID + 仿真混合，加入 `F` 和 planner 评测，验证几何监督与 real+sim 泛化增益。
- 仿真数据的主要用途是 OOD 泛化和鲁棒性，不作为 v1 核心假设的唯一证据。
- Stage 3 必做混合比例消融：`10/30/50% sim`。

## 7. 损失函数设计原则
- 需要借鉴 PointWorld，但不能照搬。
- 原因是 PointWorld 更偏 3D flow 主导训练，而本方案的主干是 JEPA latent prediction。
- 推荐总式：
  `L = w1 * L_jepa + w2 * L_act + w3 * L_flow + w4 * L_plan + w5 * L_reg`
- 各项定位：
  `L_jepa`：主干 latent prediction，一致性目标。
  `L_act`：动作条件一致性，避免模型忽略动作。
  `L_flow`：借鉴 PointWorld 的几何辅助监督，只在高质量样本上启用。
  `L_plan`：规划可用性或价值约束，早期保持轻量。
  `L_reg`：稳定性正则，如 feature regularization、temporal smoothness。
- 核心原则是“JEPA 主导，flow 辅助，质量门控监督”。

## 8. 可视化与监控
- 使用 `W&B + TensorBoard` 双写。
- 训练指标：
  `loss_jepa`, `loss_act`, `loss_flow`, `total_loss`
  `grad_norm`, `gpu_mem`, `data_wait_ratio`
- 数据质量指标：
  `quality_mask_usage_rate`
  `depth/extrinsics pass rate`
- 评测指标：
  `success_rate`, `sample_efficiency`, `planning_latency_ms`, `control_hz`
- 失败案例面板：
  外参漂移
  深度失真
  接触失败
  动作错配

## 9. 执行边界
- v1 目标是验证核心假设和管线可复现，不是一次完成最终投稿规模。
- 若 PointWorld 处理版 DROID 不可得，则立即转入 DROID 子集复刻 curation，不等待外部 release。
