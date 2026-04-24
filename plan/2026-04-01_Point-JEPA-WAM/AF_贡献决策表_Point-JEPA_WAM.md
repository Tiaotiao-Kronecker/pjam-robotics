# 贡献决策表（Point-JEPA WAM）

> 更新时间：2026-04-01
> 说明：先并行保留多个候选贡献，按阶段实验结果择优确定主贡献。

| 候选贡献 | 成功阈值（建议） | 必做实验 | 淘汰条件 |
|---|---|---|---|
| 1. 跨 embodiment 动作对齐贡献（`point-flow action token`） | 相对 `joint/cartesian` 在跨域任务成功率提升 `>=10%`，且 3 seeds 中至少 2 个显著（95% CI 不重叠） | `joint vs cartesian vs point-flow`；zero-shot 新场景；few-shot 10/30/60min 适配 | 提升 `<5%` 或仅单任务有效；结果对 seed 极敏感 |
| 2. 低算力闭环控制贡献（JEPA efficiency） | 同等算力预算下：成功率不降（`±2%` 内）且 planning latency 降 `>=20%` 或 control Hz 升 `>=25%` | 同预算对比 `JEPA` vs reconstruction/diffusion-latent；记录 GPUh、latency、Hz | 只能“更快但明显更差”或“更好但更贵” |
| 3. 几何监督增益贡献（`JEPA + flow head`） | 接触密集任务成功率相对 JEPA-only 提升 `>=8%`，并降低失败率（滑脱/错位）`>=15%` | with/without `flow head`；按任务类型分组（接触密集 vs 非接触） | 仅在少数场景偶发有效；外参或深度质量轻微波动即失效 |
| 4. 多源数据融合贡献（canonical action + mix） | multi-source 相比 best single-source 在 OOD 成功率提升 `>=8%`，ID 不退化超过 `3%` | single-source vs multi-source；混合比例消融（20/50/80） | OOD 无提升或 ID 明显退化（`>5%`）；训练不稳定 |
| 5. 表示-规划协同贡献（latent 可规划性） | 固定 planner 下，PJ-WAM latent 的目标到达率提升 `>=10%`，且 rollout 误差更低 | 固定同一 MPC/CEM 超参，对比不同 latent（JEPA、reconstruction、baseline WM） | 改 planner 超参即可抹平差异；表示本身无稳定优势 |
| 6. 失败模式可解释性贡献（诊断价值） | 失败类型预测 AUC `>=0.80`，且能提前预警性能退化 | 建立失败 taxonomy；quality、flow、latency 与失败相关性分析 | 只能事后解释，无法提前预测；与性能无稳定相关 |

## 决策规则
- 每个候选先做最小证据实验。
- 满足成功阈值且可复现（至少 3 seeds）才保留。
- 第 4 周评审时，确定“主贡献 1 项 + 次贡献 1 项”，其余降级为附录或删除。
