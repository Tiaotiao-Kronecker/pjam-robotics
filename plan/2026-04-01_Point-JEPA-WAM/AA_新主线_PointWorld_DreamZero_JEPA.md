# 新主线建议：PointWorld x DreamZero x JEPA（2026版）

> 更新时间：2026-04-01
> 目标：做一条比“动作一致性微调”更有新颖度和扩展价值的主投稿线。

## 1. 为什么这条线更有价值
- PointWorld（arXiv:2601.03782）给了一个强几何归纳偏置：动作和状态统一到 3D point flow。
- DreamZero（arXiv:2602.15922）给了强结果导向范式：World Action Model（WAM）直接做零样本策略。
- V-JEPA 2 / V-JEPA 2.1（arXiv:2506.09985 / 2603.14482）给了更稳的自监督预测表征，减少像素级生成负担。

核心机会：把“可迁移的几何动作表征（Point flow）”和“可扩展的表征预测（JEPA）”合并成一个可规划、可控制、可扩展的世界模型。

## 2. 主课题（推荐）
## 课题A2：Point-JEPA World Action Model（PJ-WAM）

### 2.1 研究问题
- Q1：用 3D point flow 取代关节空间动作条件，是否能提升跨 embodiment 泛化？
- Q2：JEPA 式 latent prediction 是否比重像素/扩散训练更样本高效？
- Q3：在同等计算预算下，能否接近 DreamZero 的泛化趋势但以更低算力实现？

### 2.2 方法框架
- Encoder：RGB-D -> 3D token（点云/体素混合 token）。
- Action 表征：把末端执行器运动与接触候选点编码为 point-flow action token。
- Dynamics：JEPA predictor 预测未来 latent（不先追求像素重建）。
- Planner：在 latent 空间做 CEM/MPC 规划，输出动作序列。
- Optional decoder：仅用于可视化或离线评测，不作为核心训练目标。

### 2.3 数据集建议
- 机器人主数据：DROID + BridgeData V2。
- 跨 embodiment：Open X-Embodiment（选取机械臂子集先做）。
- 可选 3D 强化：引入模拟器生成的 RGB-D 轨迹做 domain mix。

### 2.4 评测设置
- 零样本泛化：新场景、新物体、新视角。
- 少样本适配：新 embodiment 10/30/60 分钟数据。
- 任务：pick-place / push / drawer / deformable 简单任务。

### 2.5 指标
- 成功率（Success@N rollout）
- 平均任务进度（task progress）
- 样本效率（达到阈值成功率所需轨迹数）
- 规划时延（ms/step）与闭环频率（Hz）

### 2.6 关键消融
- action 表征：joint-space vs Cartesian vs point-flow
- 表征学习：JEPA predictor vs 重建型 predictor vs diffusion latent predictor
- 模型结构：2D token-only vs 2D+3D fusion token
- 训练数据：单数据源 vs 多数据源混合
- 规划器：MPC horizon / CEM sample size / cost 设计

### 2.7 预期结论模板
- 几何动作表征 + JEPA 预测可显著提升跨 embodiment 泛化与样本效率。
- 在相近或更低预算下，获得接近 DreamZero 风格的 OOD 泛化收益。
- 方法具备清晰扩展路径：单卡验证 -> 8xH200 放大。

## 3. 备选课题（可并行）
## 课题B2：DreamZero-Lite（小模型实时 WAM）
- 目标：不是复现 14B，而是做 0.3B-1B 级的 WAM-lite，证明“实时闭环 + 低成本”。
- 关键点：蒸馏 DreamZero 风格视频-动作联合建模到小模型。
- 投稿亮点：在中等硬件实现实时闭环和可复现配方。

## 4. 风险与应对
- 风险1：RGB-D 与真实控制时钟不同步 -> 先做严格时间对齐和插值基线。
- 风险2：多源数据 action 语义不一致 -> 建立统一 action schema（末端位姿 + gripper state）。
- 风险3：JEPA latent 难以直接优化控制目标 -> 加入轻量 task/value head 作为规划代价学习。

## 5. 投稿建议
- 首选：CoRL / RSS / ICRA（机器人世界模型与策略泛化）
- 冲刺：NeurIPS / ICLR（若跨任务+跨 embodiment 证据链完整）
