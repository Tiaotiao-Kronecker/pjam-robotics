# Action-PF 中的 Anchor 是什么

> 更新时间：2026-04-10

## 1. 一句话定义
- `anchor` 是从当前时刻的 3D 点云里选出来的一小批代表点。
- 它们不是新的传感器，不是真实控制量，也不是要预测的 label。
- 它们的作用是把“抽象动作向量”绑定到“具体空间位置”上。

## 2. 为什么需要 anchor
- 原始动作 `action_canonical` 只有 `7D`：
  `dx, dy, dz, droll, dpitch, dyaw, gripper`
- 如果直接把这 7 维送进模型，模型只知道“手要怎么动”，不知道“场景里哪些位置会受影响”。
- 而世界模型要学的是：
  同一个动作在不同几何状态下，后果不同。
- 所以我们需要把动作写成一种“带空间语义的条件信号”。
- `anchor` 就是这个桥梁。

## 3. 可以把它理解成什么
- 可以把 `anchor` 理解成“动作附着点”。
- 或者理解成“从场景中采样出来的一组支持点”，用来近似一个稀疏的 action-conditioned flow field。
- 没有 anchor 时，动作是全局向量。
- 有了 anchor 后，动作变成“对这些空间点分别意味着什么”。

## 4. 单步抓取例子

### 4.1 场景
- 机械臂手爪正在杯子旁边。
- 当前相机和深度重建得到一个点云：
  - 一些点在杯口附近
  - 一些点在杯壁
  - 一些点在桌面
  - 一些点在远处背景
- 末端执行器位置：
  `ee = [0.50, 0.00, 0.20]`
- 当前动作：
  `action = [+0.02, 0.00, 0.00, 0.00, 0.00, +0.10, 0]`
  含义是“向前移动 2cm，同时有一点绕 z 轴旋转，夹爪状态不变”。

### 4.2 如果没有 anchor
- 模型只看到这 7 个数。
- 它不知道：
  - 这次动作主要影响杯子附近的点，还是桌面的点
  - 哪些点离 gripper 很近
  - 旋转对不同空间位置的影响方向不同
- 结果就是动作条件太抽象，容易退化成“只学平均运动趋势”。

### 4.3 有了 anchor 之后
- 我们从点云里选 `K=64` 个点作为 anchor。
- 当前 `geom_v2` 的策略是：
  - 一部分选距离 EE 最近的点，保留接触区和操作区细节
  - 一部分从剩余点里均匀抽样，保留全局上下文
- 于是可能得到这样的 anchor：
  - `a1`: 杯口边缘点，离 gripper 很近
  - `a2`: 杯壁点，离 gripper 中等
  - `a3`: 桌面点，离 gripper 较远
  - `a4`: 背景点，很远

### 4.4 每个 anchor 上会构造什么 token
- 对每个 anchor，都构造一个 token。
- 在当前 `geom_v2` 实现里，一个 token 包含：
  - `anchor_xyz`
  - `anchor_rel_ee = anchor - ee`
  - `translation_xyz`
  - `weighted_translation`
  - `rotation_xyz`
  - `weighted_rotation_proxy`
  - `gripper`
  - `distance_ratio`
  - `influence_weight`
  - `local_anchor_flag`

### 4.5 直观解释
- 对 `a1`，因为它离 EE 最近：
  - `distance_ratio` 小
  - `influence_weight` 大
  - `local_anchor_flag = 1`
  - 它对应的 token 会强烈表示“这个点很可能被这次动作影响”
- 对 `a4`，因为它离 EE 很远：
  - `distance_ratio` 大
  - `influence_weight` 很小
  - token 仍然保留，但影响弱很多
- 这样模型就能区分：
  “同样是这次动作，杯口附近点和远处背景点，不该被等同对待”。

## 5. 为什么不直接对全部点做 point-flow
- 直接对全部点做 dense point-flow，语义最完整，但成本更高：
  - 点数大
  - IO 大
  - token 数大
  - 在当前本机和 v1 管线下，调试成本也更高
- 所以现在的 `anchor` 更像一个折中方案：
  - 保留几何空间信息
  - 但用稀疏 token 替代 dense flow
- 可以把它理解成“稀疏几何动作条件”，而不是完整的点级世界更新。

## 6. 它和 PointWorld 的关系
- PointWorld 更接近：
  给定点云和动作，学习更直接的 point-level motion / world flow 结构。
- 我们当前的 `anchor-token` 路线更接近：
  先把动作转成几何相关 token，再把它作为 JEPA predictor 的条件输入。
- 所以它不是在完全复刻 PointWorld。
- 它是在借 PointWorld 的核心直觉：
  “动作应该在几何空间里表达，而不只是关节或末端 7D 向量。”

## 7. 它和当前网络的关系
- 当前主线不是“先精确预测每个点，再单独规划”。
- 而是：
  - 编码当前观测得到 `z_t`
  - 用 `anchor-token` 表达动作条件
  - 预测下一时刻 latent `z_{t+1}`
- 所以 `anchor` 的本质作用是：
  把动作从“控制空间”映射成“几何感知的条件空间”。

## 8. 当前 `geom_v2` 相比旧版 `v1` 增强了什么
- 旧版 `v1`：
  - anchor 近似均匀采样
  - 只有距离加权平移
  - 旋转和夹爪是广播到每个 token 的弱条件
- 新版 `geom_v2`：
  - 加入 EE-biased local anchor 选择
  - 显式加入 `anchor_rel_ee`
  - 显式保留未加权的平移量
  - 加入 `weighted_rotation_proxy`
  - 加入 `distance_ratio`
  - 加入 `local_anchor_flag`
- 目的就是让 token 更像“局部几何受力/受影响描述”，而不是简单复制动作。

## 9. 一句话总结
- `anchor` 不是为了替代点云。
- 它是为了从点云中选出一组空间参考点，让模型知道：
  这次动作主要和场景中的哪些位置相关，以及相关程度如何。

## 10. PointWorld / 当前 Stage 2 / 未来 Stage 3 结构对照

### 10.1 PointWorld 风格
```text
point cloud_t + action_t
          |
          v
   point/world flow model
          |
          v
point cloud_{t+1} or flow field
```

- 核心重点：直接建模几何世界怎么动。
- 几何是主目标，不是辅助条件。

### 10.2 我们当前 Stage 2
```text
frames_t -----------------> image encoder --------> z_t
point cloud_t + action_t -> anchor tokenizer ----> a_t_pf

                      (z_t, a_t_pf)
                             |
                             v
                        JEPA predictor
                             |
                             v
                          z_{t+1}
```

- 核心重点：预测下一时刻 latent。
- `anchor-token` 的作用：把动作翻译成几何感知条件。
- 这里没有直接监督 dense point-flow。

### 10.3 我们未来 Stage 3
```text
frames_t -----------------> image encoder --------> z_t
point cloud_t + action_t -> anchor tokenizer ----> a_t_pf

                      (z_t, a_t_pf)
                             |
                             v
                        JEPA predictor
                             |
                             +------> z_{t+1}
                             |
                             +------> flow / geometry head
                                             |
                                             v
                                      sparse or dense world-flow
                                             |
                                             v
                                      planner / control evaluation
```

- 核心重点：在保留 JEPA 主干的前提下，再把几何监督和规划评测接进来。
- 也就是：
  - Stage 2 先验证 `action_pf` 是否真的帮助 latent dynamics
  - Stage 3 再验证几何监督和 planner 是否带来额外增益

### 10.4 一句话对比
- PointWorld：先建几何世界运动。
- 当前 Stage 2：先用几何动作条件帮助 latent prediction。
- 未来 Stage 3：再把几何头和规划闭环补齐。

## 11. `geom_v3` 这轮具体补了什么
- `geom_v2` 的主要问题是：
  - 虽然已经有了 `anchor_rel_ee` 和旋转代理项
  - 但每个 anchor 仍然更像“单点特征”
  - 缺少它周围局部几何环境的信息
- 所以 `geom_v3` 补了两层东西。

### 11.1 token 侧：局部邻域几何摘要
- 对每个 anchor，再取一小组最近邻点。
- 从这组近邻里提取：
  - `local_mean_offset`
  - `local_std`
  - `local_radius`
  - `local_density`
  - `translation_alignment`
  - `rotation_alignment`
- 这让 token 不只知道“我在哪”，还知道“我附近这块局部几何长什么样”。

### 11.2 encoder 侧：不再只做均值池化
- 旧版编码器基本是对 token 做简单 mean pooling。
- `geom_v3` 默认改成 `attention_max`：
  - attention pooling 负责强调更关键的 token
  - max pooling 保留局部最强响应
- 直觉上更接近：
  “操作相关 token 不该和背景 token 被完全平均掉”。

### 11.3 和 Stage 3 skeleton 的关系
- `geom_v3` 的 token encoder 现在已经能输出更稳定的 per-token hidden feature。
- 这些 hidden feature 正好可以给未来的 sparse flow head 使用。
- 所以这轮不是只做了 Stage 2 改进，也把 Stage 3 需要的接口准备好了。

## 12. 当前实现结论
- `geom_v2` 已经证明：
  几何增强 token 比旧版 `11D action_pf` 更有效。
- `geom_v3` 的目标不是再去讨论“要不要几何动作条件”，而是继续提高：
  - token 本身的局部语义质量
  - token 聚合时的信息保真度
- 所以下一轮主线评估应该是：
  `stage1_jepa` vs `stage2_use_action_pf_geom_v2` vs `stage2_use_action_pf_geom_v3`
