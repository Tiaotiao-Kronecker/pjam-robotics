# 损失函数设计说明 - 借鉴 PointWorld，但不照搬

> 更新时间：2026-04-01

## 1. 结论
- 损失函数需要向 PointWorld 学习，但不能直接照搬。
- 原因是 PointWorld 的训练核心更偏 3D point-flow world model，而当前方案的主干是 JEPA latent prediction。
- 因此需要采用“JEPA 主损失 + PointWorld 风格几何辅助监督 + 质量门控”的设计。

## 2. 推荐总式
- `L = w1 * L_jepa + w2 * L_act + w3 * L_flow + w4 * L_plan + w5 * L_reg`

## 3. 各项作用
- `L_jepa`
  负责主干 latent prediction，是整个网络的核心训练信号。
  目标是学习可规划、可迁移的世界状态表征，而不是生成像素。

- `L_act`
  负责动作条件一致性。
  目的是防止模型学习到“只靠视觉上下文预测未来”，忽略动作输入。

- `L_flow`
  借鉴 PointWorld 的 3D 几何监督。
  只在高质量深度和外参样本上启用，避免噪声标签污染主干。
  用于强化接触、位移、局部几何变化等控制关键信号。

- `L_plan`
  用于约束 latent 是否真正可用于规划。
  在 v1 中只建议轻量启用，不作为最早期主损失。

- `L_reg`
  用于训练稳定性。
  包括 feature regularization、temporal smoothness、planner output smoothness 等。

## 4. 与 PointWorld 的关系
- 学习的部分：
  质量更高的 3D supervision。
  point-flow 对动作和世界变化的几何建模。
  real+sim 结合的后期增强思路。

- 不直接照搬的部分：
  不以 3D flow 作为唯一主导训练目标。
  不让几何监督在低质量样本上主导训练。
  不把整个 world model 设计成 PointWorld 的纯 3D 形态。

## 5. 分阶段启用建议
- Stage 1：`L_jepa`
- Stage 2：`L_jepa + L_act`
- Stage 3：`L_jepa + L_act + L_flow (+ L_plan)`

## 6. 设计原则
- 主干必须由 JEPA 驱动。
- 几何信息必须作为高质量辅助监督存在。
- 规划项必须服务控制可用性，而不是过早增加训练复杂度。
- 若外参、深度质量不稳定，应先降低 `L_flow` 权重，而不是直接修改主干结构。
