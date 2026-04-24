# 12周执行计划（PointWorld x DreamZero x JEPA）

## Week 1-2：基线与数据统一
- 整理 DROID / BridgeData V2 的动作格式，统一成末端位姿+夹爪状态。
- 跑通最小 JEPA video encoder + predictor（先 2D，再接 RGB-D）。
- 建立统一评测脚本（成功率、任务进度、推理时延）。

## Week 3-4：Point-flow action tokenizer
- 实现 point-flow action token 生成模块。
- 对比 joint/cartesian/point-flow 三种动作条件注入。
- 产出第一轮消融（小数据，快迭代）。

## Week 5-6：latent planning 闭环
- 接入 CEM/MPC，在 latent space 做规划。
- 在 2-3 个 manipulation 任务上形成可复现闭环。
- 记录端到端时延与失败模式。

## Week 7-8：跨场景/跨 embodiment 验证
- 做 zero-shot 场景泛化实验。
- 做 10/30/60 分钟少样本 embodiment 适配。
- 形成主结果表 v1。

## Week 9-10：补强与扩展
- 加入 JEPA vs reconstruction vs diffusion latent predictor 对比。
- 加入多源数据混合策略消融（比例与采样策略）。
- 固化最优配置，准备多卡扩展脚本。

## Week 11-12：写作与开源
- 论文图表：主结果 + 消融 + 失败案例分析。
- 开源：数据预处理、训练、评测一键脚本。
- 若核心结论稳定，迁移 8xH200 做放大版实验。
