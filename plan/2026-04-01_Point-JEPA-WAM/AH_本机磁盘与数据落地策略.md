# 本机磁盘与数据落地策略

> 更新时间：2026-04-01
> 目的：根据当前机器剩余磁盘空间，约束 DROID / PointWorld 风格数据的下载、缓存和预处理方案。

## 1. 当前机器磁盘状态
- 根分区是单块 `1.8T NVMe`，挂载在 `/`。
- 当前可用空间约 `1.3T`，已用约 `478G`。
- 没有额外挂载的数据盘，所有数据、环境、实验产物都共享这一块盘。

## 2. 当前主要占用
- `/home/user/dataset`: `42G`
- `/home/user/miniconda3`: `105G`
- `/home/user/projects`: `49G`
- `/home/user/dataset/EgoDex`: `35G`
- `/home/user/miniconda3/pkgs`: `11G`

## 2.1 已执行清理
- `bridge` 相关数据已移除：
  - `/home/user/dataset/bridgeV2`
  - `/home/user/dataset/bridgeV2_partial.zip`
  - `/home/user/dataset/bridgeV2_results`
  - `/home/user/dataset/bridgeV2_spatrack`
  - `/home/user/dataset/bridgeV2_spatrack_test`
  - `/home/user/dataset/upload_data/bridge_with_depth.zip`
- 本次清理合计释放约 `314G`。

## 3. 对数据路线的直接约束
- 不能本地下载完整 DROID RLDS。
  官方 RLDS 版本约 `1.7TB`，超过当前单盘可用空间。
- 不能本地下载完整 DROID raw。
  官方 raw stereo HD 版本约 `8.7TB`，non-stereo raw 也约 `5.6TB`，都远超本机空间。
- 不能本地跑完整 PointWorld 全量数据生成。
  PointWorld `data` 分支明确说明完整流程是 multi-terabyte，若重跑并保留中间产物，所需空间可超过 `10TB`。

## 4. 可行策略
- v1 只能走 `DROID 子集 + 流式/有界缓存 + 单版本预处理`。
- 本机不存放全量 DROID，只存放：
  - 小规模调试样本
  - 任务相关的 curated 子集
  - 一套有效的预计算点云或 flow 资产
- PointWorld 风格流程只复刻到“任务相关核心子集”，不能全量复制其数据管线。
- 仿真数据延后到 Stage 3，再以有限比例混入，不提前下载大规模原始资产。

## 5. 推荐空间预算
- 安全保留空间：`250G`
  用于系统、conda、临时文件、开发缓存和突发实验。
- 本项目可支配预算：`850G - 950G`
  这仍然要求项目期间只保留一套主数据版本和一套主预处理版本，避免多版本并存。

## 6. 推荐分配
- DROID 流式缓存：`150G - 200G`
- curated manifest / parquet / index：`100G - 150G`
- 预计算点云 / flow / 几何资产：`250G - 350G`
- 模型权重 / checkpoints / optimizer states：`120G - 200G`
- logs / 可视化 / 导出视频：`30G - 50G`
- scratch / tmp 余量：`50G - 80G`

## 6.1 权重与检查点策略
- 需要显式为训练权重预留空间，不能把所有空间都分给数据。
- 推荐保留策略：
  - 最近 `k=3` 个训练 checkpoint
  - 每阶段 `best` checkpoint 各 `1-2` 个
  - 单独保存一套可发布/可复现实验权重
- 不保留长期无用的 optimizer states 和每个 epoch 全量快照。
- 一旦进入 8xH200 扩展阶段，建议把大规模 checkpoint 存储迁到单独盘或对象存储，本机只保留 resume 所需最小集合。

## 7. 操作策略建议
- 第一阶段：
  使用 `droid_100` 或极小子集做 loader / schema / smoke test。
- 第二阶段：
  改为流式读取 DROID RLDS，只把通过 curation 的任务子集落到本地。
- 第三阶段：
  只对最终训练子集离线预计算点云和几何监督资产。
- 第四阶段：
  Stage 3 才引入仿真，并限制为少量 mix，不下载或生成全量仿真资产。

## 8. 可回收空间候选
- `miniconda3/pkgs` 的包缓存约 `11G`，属于相对安全的回收对象。
- `.cache` 约 `2.9G`，回收收益小但安全。
- 若后续不再使用 `EgoDex`，仍可进一步释放约 `35G`。

## 9. 对当前研究计划的结论
- 现有磁盘足以支撑：
  - DROID 中到较大规模子集
  - 单版本离线点云与几何监督预处理
  - 本地保存有限数量的训练权重和 checkpoint
  - Stage 3 的有限仿真混合
- 现有磁盘不足以支撑：
  - 全量 DROID raw
  - 全量 DROID RLDS + 预处理并存
  - 全量 PointWorld 风格数据复刻
- 因此当前计划必须坚持：
  `DROID 先行 -> 子集 curation -> 单版本预处理 -> 后置仿真`

## 10. 参考来源
- DROID 官方文档：
  https://droid-dataset.github.io/droid/the-droid-dataset
- DROID policy repo（1.7TB RLDS，2GB droid_100，2025-04-22 提供 36k episodes 改进标定）：
  https://github.com/droid-dataset/droid_policy_learning
- PointWorld `data` 分支（multi-terabyte，重跑可超过 10TB）：
  https://github.com/NVlabs/PointWorld/blob/data/README.md
