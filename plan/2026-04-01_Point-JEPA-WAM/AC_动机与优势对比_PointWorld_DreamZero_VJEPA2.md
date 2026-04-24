# 动机与优势对比：Point-JEPA WAM vs PointWorld / DreamZero / V-JEPA 2

> 更新时间：2026-04-01（Asia/Shanghai）
> 说明：本文档中的“预期优势”属于研究假设，需要通过后续实验验证。

## 1. 研究动机

## 1.1 为什么不继续原 A 线（动作一致性微调）
- 原方案更偏向对现有视频模型的后验修补，创新点主要在训练策略，容易被审稿认为 incremental。
- 机器人控制里真正难点通常是跨 embodiment 动作语义不统一、几何接触关系建模不足、闭环时延受限，而非单纯画质。
- 因此主线升级为：几何动作表征 + 表征预测动力学 + 可规划控制闭环。

## 1.2 新主线的核心思想
- 用 PointWorld 的几何归纳偏置（3D point flow）解决“动作语义对齐”。
- 用 JEPA（V-JEPA 2/2.1）把训练目标放在 latent prediction，降低对像素重建/扩散的依赖。
- 借鉴 DreamZero 的 World Action Model 范式，把 world model 直接用于闭环策略与规划。

## 2. 概念澄清：两种 flow
- `action flow`：动作表示方式（把关节命令映射到几何空间动作 token）。
- `world point flow`：世界状态演化目标（场景点/区域在 3D 中如何运动）。

两者并不冲突，可同时存在于一个模型：
- 主干做 JEPA latent prediction：`(z_t, a_t^pf) -> z_{t+1}`
- 辅助头做 world flow 预测：`z_{t+1} -> F_{t->t+1}`
- 总损失：`L = L_jepa + lambda * L_flow`

这意味着：模型以可规划 latent 为主学习目标，同时保留几何可解释性监督。

## 3. 相对 PointWorld 的预期优势（待验证）
- 更强跨域语义吸收能力：JEPA 主干可吸收更大规模视频表征先验，不仅依赖机器人轨迹分布。
- 更稳的训练目标：latent 预测作为主目标，对噪声深度/标定误差通常更鲁棒；flow 作为辅助几何约束。
- 更灵活模态使用：可在 RGB-only 场景运行，3D/RGB-D 作为增强分支接入。

## 4. 相对 DreamZero 的预期优势（待验证）
- 更低算力门槛：目标是 0.3B-1B 级可运行闭环，而非 10B+ 级别大规模扩散 WAM。
- 更直接的跨 embodiment 动作对齐：使用 point-flow action token，弱化机器人本体关节定义差异。
- 更易做清晰消融：action representation、predictor 目标、planner 可分离评估。

## 5. 相对 V-JEPA 2 / 2.1 的预期优势（待验证）
- 在 manipulation 任务上几何精度可能更高：加入 point-flow 监督后，接触与位移关系更明确。
- 动作语义层面对齐更早：不只在 latent dynamics 对齐，也在 action token 层完成几何统一。
- 规划代价更自然：可联合“latent 目标距离 + 几何误差”构造 MPC cost。

## 6. 论文可主张的核心假设
- H1：point-flow 动作表示优于 joint/cartesian 表示，提升跨 embodiment 泛化。
- H2：JEPA latent prediction 比重建/扩散主目标更样本高效。
- H3：几何辅助监督（world flow head）可提升接触密集任务稳定性。

## 7. 如何验证这些优势（主表与消融建议）
- 主表：success rate、sample efficiency、planning latency（ms/step）、闭环频率（Hz）。
- 跨域表：新场景/新物体/新视角 zero-shot，和 10/30/60 分钟少样本适配。
- 关键消融：
  - action 表示：joint vs cartesian vs point-flow
  - predictor：JEPA vs reconstruction vs diffusion-latent
  - 监督：with/without flow head
  - 数据策略：单数据源 vs 多数据源混合

## 8. 预期贡献边界（避免过度承诺）
- 不承诺全面超越 DreamZero 的规模上限；目标是“低算力条件下的可复现与泛化效率”。
- 不承诺替代 PointWorld 的所有几何能力；目标是“将几何优势与 JEPA 可扩展性整合”。
- 不承诺 V-JEPA2 全场景最优；目标是“在控制相关任务上取得更强可用性”。

## 9. 关键参考
- PointWorld: https://arxiv.org/abs/2601.03782
- DreamZero / World Action Models are Zero-shot Policies: https://arxiv.org/abs/2602.15922
- V-JEPA 2: https://arxiv.org/abs/2506.09985
- V-JEPA 2.1: https://arxiv.org/abs/2603.14482
