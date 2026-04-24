# 数据与产物目录布局规划

> 更新时间：2026-04-01
> 目标：明确原始下载、流式缓存、curated parquet、几何资产、checkpoint 和 logs 的落盘位置与配额。

## 1. 总原则
- 数据和训练产物分根目录管理，避免 repo 与大文件混放。
- 原始数据、可再生缓存、不可再生产物分开存放。
- 所有路径必须在单盘空间预算内，且可被磁盘监控器单独统计。

## 2. 根目录设计
- 数据根目录：
  `/home/user/dataset/pjwam`
- 运行产物根目录：
  `/home/user/runs/pjwam`
- 代码仓库根目录：
  后续若建仓库，建议放在 `/home/user/projects/point-jepa-wam`
- 原则：
  代码仓库内不直接保存大 checkpoint 和几何资产，只保留配置和轻量导出。

## 3. 五类数据的明确落点
- 1. 原始下载放哪
  `/home/user/dataset/pjwam/raw`
  作用：保存原始 DROID 小样本、下载清单、必要的压缩包或元数据
  预算：`80G - 120G`
  规则：不保留完整 DROID raw 或完整 RLDS 镜像

- 2. 流式缓存放哪
  `/home/user/dataset/pjwam/cache`
  作用：保存 RLDS 读取缓存、下载临时文件、解码缓存
  预算：`120G - 180G`
  规则：视为可再生资产，可定期清理

- 3. curated parquet 放哪
  `/home/user/dataset/pjwam/curated/v1`
  作用：保存 manifest、parquet、window index、quality reports
  预算：`100G - 150G`
  规则：这是训练输入的主事实来源，必须版本化

- 4. 点云/flow 资产放哪
  `/home/user/dataset/pjwam/geometry/v1`
  作用：保存离线点云、refined depth、refined extrinsics、flow 监督资产
  预算：`250G - 350G`
  规则：只保留当前主版本；旧版本迁移或删除，不在本机并存

- 5. checkpoint 和 logs 放哪
  `/home/user/runs/pjwam`
  作用：保存 checkpoints、optimizer states、TensorBoard、W&B 离线文件、评测导出
  预算：`150G - 220G`
  规则：按实验 ID 分目录；大 checkpoint 不放 repo

## 4. 目录层级建议
- `/home/user/dataset/pjwam/raw/droid_100`
- `/home/user/dataset/pjwam/raw/manifests`
- `/home/user/dataset/pjwam/cache/rlds`
- `/home/user/dataset/pjwam/cache/tmp_decode`
- `/home/user/dataset/pjwam/curated/v1/parquet`
- `/home/user/dataset/pjwam/curated/v1/index`
- `/home/user/dataset/pjwam/curated/v1/reports`
- `/home/user/dataset/pjwam/geometry/v1/pointcloud`
- `/home/user/dataset/pjwam/geometry/v1/flow`
- `/home/user/dataset/pjwam/geometry/v1/calib`
- `/home/user/runs/pjwam/exp_<id>/checkpoints`
- `/home/user/runs/pjwam/exp_<id>/logs`
- `/home/user/runs/pjwam/exp_<id>/eval`

## 5. 生命周期策略
- `raw`
  下载后尽量只保留最小必要集
- `cache`
  明确为可再生，不进入长期存档
- `curated`
  作为主数据事实表，保留当前稳定版本
- `geometry`
  只保留当前训练版本，旧版本及时回收
- `runs`
  最近实验保留完整，老实验仅保留 best checkpoint 与总结

## 6. 与磁盘监控器的配合
- 监控器必须对以下目录单独统计：
  - `/home/user/dataset/pjwam/raw`
  - `/home/user/dataset/pjwam/cache`
  - `/home/user/dataset/pjwam/curated`
  - `/home/user/dataset/pjwam/geometry`
  - `/home/user/runs/pjwam`
- 每日输出 top-k 占用和增长最快目录。

## 7. 当前落地结论
- 原始下载放：
  `/home/user/dataset/pjwam/raw`
- 流式缓存放：
  `/home/user/dataset/pjwam/cache`
- curated parquet 放：
  `/home/user/dataset/pjwam/curated/v1`
- 点云/flow 资产放：
  `/home/user/dataset/pjwam/geometry/v1`
- checkpoint 和 logs 放：
  `/home/user/runs/pjwam`

## 8. 后续动作
- 先按上述路径建立目录和配额。
- 再将下载脚本、curation 脚本和训练脚本全部改为显式接收这些目录参数。
- 监控器配置默认也指向这些路径。
