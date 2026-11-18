# 技术面试与能力评估：项目知识图谱及测试蓝图

基准：2026-11-06，Git HEAD `ae999f1ccbdb60cc1317637c24ea10d69a61c474`。角色：人工智能项目技术面试官与能力评估导师。状态：仅完成调查，尚未正式测试，用户能力全部待评估。

## 1. 调查范围与证据等级

- 全库静态盘点：15 个源码/测试目录，490 个 Python 文件、72,827 行、4,165 个声明节点；全部读取并经 AST 解析。另读取解析 `configs/` 与 `experiments/configs/` 的62份配置。详细文件 SHA256、类/函数、行号、参数、返回注解、返回表达式、导入、调用表达式及配置值见 [源代码索引](2026-11-06-project-source-index.json)。
- 深读主链路：场景任务与数据生成、BEV、模型、训练、恢复采样、MPC、执行、碰撞、指标及轮式迁移关键实现；不是对全部 72,827 行的逐行人工认证。
- 实物读取：V8 train/val/test 及环视修复 train-balanced 的 NPZ 数组头、dt、schema、BEV 元数据；未重新读取全部 BEV 数值或完整重做数据质量审计。
- 实验读取：历史 E5、LT32 原始 JSON，LT30/34/35/44 独立复核，LT45/46 原始 JSON、inspect 日志，LT46 定向诊断报告、日志尾部及退出记录。
- 文档参考：需求、架构相关章节、模型/控制 Spec、训练指南、验收台账、轮式迁移状态、2026-11-05 全项目诊断及轮式验收报告。历史文档是有日期的证据，不能覆盖后续源码或实验。
- 本轮不运行测试、模型训练或闭环评测，不重新认证历史测试数量、全部历史哈希或所有长任务。没有从用户回答获取能力证据。

证据标记：**S**=本轮直接阅读源码；**A**=本轮直接读取落盘数据/结果/日志；**H**=历史诊断/复核记录；**U**=未知或未重新验证。静态调用表达式不是动态调用图，未能解析接收者和实际类型时保留未知。

## 2. 目录与所有权

| 目录 | Python 文件 | 主要职责 |
|---|---:|---|
| interfaces | 7 | 传感器、BEV、状态、目标、轨迹、控制与轮式类型契约 |
| sim | 17 | 场景、任务、障碍、模拟传感器、车辆模型、外廓几何 |
| planner | 8 | Hybrid A*、Reeds–Shepp、外廓检查、平滑/速度剖面、轮式专家 |
| sensor2bev | 4 | 点云/相机转 BEV 和融合 |
| dataset | 14 | 生成、保存、划分、审计、恢复监督和组件工厂 |
| model | 6 | v0/v1/v2、轨迹/停止预测、损失和末端保持 |
| training | 10 | YAML 配置、batch、训练、选型、checkpoint、阈值校准 |
| controller | 5 | 默认差速 MPC、显式受约束/终端候选、独立轮式 MPC |
| runtime | 11 | 轨迹源、闭环、执行器、安全策略、记录与终止 |
| metrics | 8 | 开环、闭环、BEV、访问状态、实际发出末点指标 |
| experiments | 57 | 配对对照、诊断及学习实验的具体机制 |
| verification | 44 | 身份冻结、独立重放、候选审计与准入 |
| scripts | 144 | 命令行入口与实验编排，不能等同于默认生产链路 |
| viz | 8 | 场景、轨迹、BEV 和结果可视化 |
| tests | 147 | 回归测试源码，本轮只读索引，未执行 |

`configs/` 保存车辆与训练配置；`data/` 保存数据；`runs/` 保存训练/评测/诊断产物；`spec/` 保存行为契约；`docs/long_tasks/` 保存长任务计划；`docs/traces/` 与 `docs/worklogs/` 保存过程索引。配置清单存在不等于相应训练已执行。

## 3. 主调用图

```mermaid
flowchart TD
  T[sim.tasks.TaskSampler / 场景与任务] --> B[dataset.build / 任务准入与重采]
  B --> G[DatasetGenerator / 专家样本]
  G --> P[HybridAStarPlanner.plan]
  G --> F[SensorBEVPipeline.capture_bev]
  P --> C[RectangleFootprintCollisionChecker]
  C --> O[sim.footprint.rectangle_pose_is_free]
  F --> L[LiDAR2BEV / Camera2BEV / BEVFusion]
  G --> N[NPZ / mask / 元数据]
  N --> D[training.data.prepare_batches]
  D --> R[training.runner / Trainer]
  R --> M[build_model / v0 v1 v2]
  R --> K[checkpoint / 校准 / 开闭环选型]
  K --> S[NetworkSource.next_trajectory]
  S --> F
  S --> M
  S --> E[ClosedLoopEngine.run]
  E --> X[MpcVehicleExecutor.propose]
  X --> Q[MPCController.compute]
  X --> V[DifferentialDriveModel.step]
  E --> C
  E --> Z[TerminalChecker / EpisodeResult / summarize]
  E --> RC[恢复状态选择]
  RC --> RP[build_recovery_sample / 专家重查询]
  RP --> N
```

轮式独立链路：`scripts/run_wheeled.py` / `scripts/calibrate_wheeled_tasks.py` → `experiments/wheeled_evaluation.py::build_wheeled_engine` → `WheeledMPCController` → `WheeledExecutor` → `KinematicBicycleModel`；教师来自 `WheeledReedsSheppPlanner`，转移审核由 `WheeledTransitionChecker` 负责。它没有自动取代上图中的旧网络/训练/恢复接口。

## 4. 模块节点：真实符号、输入输出与调用边

以下路径均相对仓库根目录。精确签名、所有辅助函数及静态调用表达式在 JSON 索引中可检索。未注解参数不凭名称推断具体类型。

| 模块及证据 | 文件、类/函数 | 输入 → 输出；连接关系 |
|---|---|---|
| 场景任务 S | `sim/scenes.py::build_scene`、`SCENE_REGISTRY`；`sim/tasks.py::TaskSampler.sample`、`Task`、`TaskGoal` | 场景名、seed、类型/难度 → 场景、起点、目标/候选、任务元数据；供数据构建与评测复原 |
| 专家准入 S | `dataset/build.py::build_task_plan`、`generate_with_retries`、`expert_maneuvers` | 配额/任务 → 已支持任务计划及生成结果；失败重采受任务单元约束，有限专家失败不是物理无解证明 |
| Hybrid A* S | `planner/hybrid_astar.py::HybridAStarPlanner.plan`、`_expand`、`_pose_index`、`_heuristic`、`_analytic_connection`、`_extract_trajectory` | start `VehicleState`、goal `GoalPose`、可选方向偏好 → **全局** `Trajectory(N,3)`；使用节点父链、运动基元、RS 候选和碰撞器 |
| RS/后处理 S/索引 | `planner/reeds_shepp.py::reeds_shepp_paths`、`ReedsSheppPath.sample`；`planner/smoothing.py::smooth_trajectory`；`planner/profile.py::trapezoidal_velocity_profile` | 位姿/半径 → 路径候选与采样；路径 → 平滑/速度剖面；后两者存在不代表每个当前生成入口都启用，具体调用须按入口确认 |
| 碰撞 S | `planner/collision.py::RectangleFootprintCollisionChecker.pose_free`、`swept_segment_free`、`check_trajectory`；`sim/footprint.py::rectangle_pose_is_free` | 环境、长宽、余量、位姿/段 → 安全 bool 或拒绝原因；被规划、执行及显式安全策略调用 |
| 模拟感知 S | `sim/sensor_sim.py::SimulatedLiDAR`、`sim/sensor_camera.py::SimulatedCamera`；`dataset/pipeline.py::SensorBEVPipeline.capture_bev` | 当前世界位姿 → 传感器帧 → 融合 `BEVTensor`；相机目标为模拟绘制，不能称真实图像识别能力 |
| BEV S | `sensor2bev/lidar_bev.py::LiDAR2BEV.to_bev`；`sensor2bev/camera_bev.py::Camera2BEV.to_bev`；`sensor2bev/fusion.py::BEVFusion.fuse` | 点云/图像与标定/当前位姿 → `(C,H,W)`；五通道语义由 `interfaces/bev.py` 定义；几何目标替换由 `dataset/target_bev.py::rasterize_goal_target` 提供 |
| 数据归档 S/A | `dataset/generator.py::TrainingSample`、`DatasetGenerator.generate/save/load/merge_archives`；`dataset/maneuver.py::audit_maneuver_consistency`；`dataset/feasibility.py::audit_trajectory_feasibility` | Task → BEV、全局 goal/state/expert trajectory、mask、dt 与元数据 → NPZ；生成及归档准入含独立审计 |
| 划分/坐标 S/A | `dataset/splits.py::split_tasks`；`training/data.py::to_local/prepare_batches/validate_model_dataset` | Task 列表 → split；全局标签/目标 → 样本局部系 `(B,T,3)` 与 `(B,3)`；运动输入 `(B,2)`；补齐与 mask，正式入口拒绝有效轨迹被 horizon 截断 |
| DAgger 式恢复 S | `scripts/build_recovery_dataset.py::main`；`dataset/recovery.py::select_recovery_candidates_with_diagnostics/build_recovery_sample` | 学习器实际访问状态、碰撞序列、原任务专家参考 → 偏离/碰撞回溯候选 → 从该状态重新规划并采集 BEV 的恢复样本；记录源任务和策略 checkpoint |
| 聚合/平衡 S | `DatasetGenerator.merge_archives`；`scripts/balance_recovery_dataset.py`；`training/data.py::recovery_sample_groups/epoch_batches/_balanced_recovery_batches` | 原专家+恢复归档 → 聚合数据/平衡 batch；配置与血统实验决定是否携带旧恢复集，不假定所有版本都是标准 DAgger 全历史累积 |
| v0 S | `model/network.py::MineParkingNet.forward/predict` | BEV、局部 goal、v/omega → 固定长度局部 `(B,N,3)`；CNN+MLP，不能当作 GRU 模型 |
| v1 S | `model/variants.py::MineParkingNetV1._context/forward_with_stop` | BEV `(B,5,H,W)`、goal `(B,3)`、state `(B,2)` → context → `TrajectoryPrediction`；CNN 条件编码+共享 GRU 解码 |
| v2 S | 同文件 `MineParkingNetV2._context/forward_with_stop` | 同类输入 → U-Net 式跳连、条件交叉注意力 → 同一 GRU 输出契约；结构存在不等于最新实验主模型 |
| GRU/停止 S | 同文件 `_ConditionedGRUDecoder.forward`、`_VariableTrajectoryMixin.predict`；`model/prediction.py::TrajectoryPrediction` | context、可选 teacher points/比例 → points `(B,H,3)`、stop logits `(B,H)`；公开 predict → 有效前缀 `Trajectory`；训练与在线截断路径分开审查 |
| 训练 S | `scripts/train_model.py::main` → `training/runner.py::run_training_from_yaml/run_training` → `training/trainer.py::Trainer._batch_loss/_run_epoch/fit` | YAML/NPZ → 模型优化、历史、checkpoint、报告；旧 `scripts/train.py` 为另一演示入口，不能混用行为 |
| 损失 S | `model/network.py::loss_fn/variable_loss_fn/endpoint_alignment_loss/terminal_pose_loss/progress_monotonicity_loss`；`model/terminal_hold.py`；`training/safety.py::SweptFootprintLoss` | 预测、标签、mask、停止 logits；可选 BEV/净空/goal → 标量；具体启用项和权重由配置决定 |
| 实验停止目标 S/H | `scripts/accepted_native_objectives.py::qualified_points/acceptance_stop_loss/objective/update`；`scripts/native_output_objectives.py::native_pose_loss` | 自由解码、原容差、几何前缀 → 实际输出相关损失与诊断；属于显式实验，不能说普通 Trainer 默认全部使用 |
| 保存与选型 S | `training/checkpoint.py::load_model_checkpoint/initialize_model_from_checkpoint`；`training/closed_loop_selection.py::ClosedLoopSelector.evaluate/select_best_checkpoint`；`training/stop_calibration.py::calibrate_stop_threshold/write_deployment_checkpoint` | 权重/配置/验证证据 → 恢复模型、候选选型、部署阈值；暖启动与完整恢复语义不同 |
| 在线轨迹 S | `runtime/sources.py::NetworkSource.begin/next_trajectory/_to_local_goal/_to_global` | 当前全局状态、目标 → 重采 BEV、局部网络输入 → **全局**参考轨迹及整条 source 链耗时 |
| MPC S | `controller/mpc.py::MPCController.compute/_align_dt/_advance_progress/_reference_points/_shift/_solve/_batch_cost` | 全局 `Trajectory`、`VehicleState` → `ControlCmd(v,omega)`；参考对齐、进度、热启动、CEM rollout 与控制首项执行 |
| 模型执行 S | `sim/vehicle_model.py::DifferentialDriveModel.step`；`runtime/execution.py::MpcVehicleExecutor.propose` | state+command+dt → 下一状态；`IdealPathExecutor` 是隔离控制误差的对照执行器 |
| 闭环 S | `runtime/engine.py::ClosedLoopEngine.run/_check_collision/_build_result`；`runtime/recorder.py::EpisodeRecord` | 起点/目标+注入组件 → 状态/指令/参考记录、`EpisodeResult`；滚动周期、执行检查和终止由引擎编排 |
| 安全候选 S/索引 | `runtime/sources.py::SafetyShieldSource/GeometricFilterSource/HierarchicalPlanningSource/ConsistentPlanSource`；`runtime/strict_footprint.py::StrictFootprintSource`；`runtime/safe_prefix.py::SafePrefixReferenceSource`；`verification/safety_candidate.py::FootprintConstrainedMPC` | 原生参考/控制+显式几何条件 → 审核、修复、保持、回退或停止；必须记录实际选择的路径与辅助条件 |
| 开环指标 S | `metrics/open_loop.py::compute_open_loop_metrics/evaluate_open_loop`；`metrics/emitted_terminal.py::emitted_terminal_metrics` | 预测、标签、mask 或实际发出前缀 → ADE/FDE/周期航向误差/末点指标；统计对象不同 |
| 闭环指标 S | `runtime/termination.py::TerminalChecker.reached/classify_oscillation`；`metrics/evaluation.py::EpisodeResult/summarize` | 实际状态/目标及回合列表 → 位姿到达、失败分类、成功/碰撞率、误差、长度、时间、跟踪及耗时 |
| 诊断矩阵 S | `experiments/validation_matrix.py::EXPERIMENT_SPECS/run_validation_experiment`；`experiments/closed_loop_evaluation.py::reconstruct_dataset_task` | 冻结任务/配置、感知源、轨迹源、执行器、安全模式 → 同协议回合报告、分组与复原失败；E1/E4 的专家不消费 BEV，名称差异本身不构成感知消融 |
| 轮式 S/A | `interfaces/wheeled.py`；`sim/wheeled_vehicle.py::KinematicBicycleModel.step`；`planner/wheeled_expert.py::WheeledReedsSheppPlanner.plan`；`controller/wheeled_mpc.py::WheeledMPCController.compute/rollout`；`runtime/wheeled_execution.py::WheeledExecutor/WheeledClosedLoopEngine` | 显式带转角状态、速度/转角命令、车型身份 → 真实采样转移/参考/执行证据；独立于旧 v/omega 契约 |

## 5. 已直接核对的数据与实验锚点

### 数据

| 归档 | 样本/张量 | 元数据 |
|---|---|---|
| `data/task_dataset/tracked_pivot_v8_3000/train.npz` | 2400；BEV `(2400,5,160,160)`；trajs `(2400,303,3)` | schema 2；dt 0.2；0.25m；四向 extent 各20m |
| 同目录 `val.npz` | 300；trajs `(300,297,3)` | 同训练空间尺度 |
| 同目录 `test.npz` | 300；trajs `(300,261,3)` | 0.5m；四向 extent 各40m；BEV 仍160×160 |
| `runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz` | 2918；trajs `(2918,303,3)` | dt 0.2；0.25m；`per_view_v2` |

以上是本轮数组头与元数据事实；任务 ID 互斥、恢复分场景数量和数组全值安全性使用历史诊断时应标记 H，不能冒充本轮重算。

### 实验

| 真实证据位置 | 已确认事实 | 限制 |
|---|---|---|
| `runs/validation/live-20261018-170806/full/E5/report.json` | completed；300回合；成功率0.68333；碰撞率0.25667；复原失败0 | 历史验证协议，不自动代表当前模型、独立test或轮式能力 |
| `runs/verification/lt32-independent-review-20261028/report.json` | native 93/300成功、157碰撞；strict 287/300成功、0碰撞 | strict含显式辅助；不是网络自身成绩 |
| `runs/verification/lt30-independent-review-20261027/review.md` | 专家索引误差与实际停止点质量可能不同向 | 历史复核证据，本轮未重跑梯度探针 |
| `runs/verification/lt34-independent-review-20261028/review.md` | 教师严格联合关口6/8；关口失败、暂停拟合 | 到达不等于0.2m余量满足 |
| `runs/verification/lt35-independent-review-20261028/review.md` | 教师固定8/8；网络首次固定7/8；网络滚动4/8 | 八例诊断，不是全量原因占比 |
| `runs/verification/lt44-independent-review-20261031/review.md` | 两个accept seed全输入联合合格16/32、14/32；均拒绝 | 32输入来自8训练任务；没有新增车辆闭环成绩 |
| `runs/verification/wheeled-calibration-formal-20261104-v3/report.json`、同级前缀 `-inspect.log` | 22/22，gate true；未导出训练、无生产资格 | 校准面板，不是全源/学习泛化 |
| `runs/verification/wheeled-coverage-formal-20261104-v1/report.json`、同级前缀退出JSON和inspect日志 | 2700完整；2446通过；run/inspect退出0；verified true而gate false | 作业成功与质量通过分开；旧源码正式快照 |
| `runs/diagnostics/wheeled-lt46-maneuver-20261104-v1/results/report.json`、`run.log`、`exit.json` | 276定向；恢复48；仍失败206；22面板保持；退出0 | formal false；未全量重测，不能拼接成新2700正式成绩 |

## 6. 实现边界与未知项

1. 默认学习闭环仍采用履带差速；新增轮式链路不能凭接口名称宣称已接通网络训练或实车。
2. v0=CNN+MLP；v1=CNN+GRU；v2=空间跳连/交叉注意力+GRU。具体训练模型以配置和checkpoint为准，不以需求中“主模型”称谓替代证据。
3. 模型最大 horizon、hidden_dim、dt、target、投影版本是实例配置；类缺省值不是所有实验参数。
4. 基础碰撞器检查完整矩形和采样扫掠；不能沿用 Hybrid A* 文件头“四角”旧注释当作真实实现。离散采样也不是连续安全数学证明。
5. 默认到达判据为位置/航向，未检查停稳持续时间。成功率需明确称位姿到达率。
6. T5元数据存在，但当前数据集评测明确标记未应用动态事件。多车位评分的完整研究贡献也不能由需求表直接认定完成。
7. 未确认全部历史恢复轮次是否严格累积；v41配置说明是暖启动权重血统而非携带全部旧恢复样本。DAgger测试必须指定实际版本。
8. 源码可证明算法路径和契约；现有小样本不能证明网络容量不足、某损失是所有失败唯一原因、轮式有限RS失败就是物理无解。
9. 轮式参数文件声明research_assumption；真实矿卡参数、硬件标定、CARLA及实车有效性没有本轮确认的实现/运行证据。
10. 所有动态多态调用的完整运行绑定、所有历史产物哈希、全部数据的难度选择偏差和几何重复程度：U。用户各模块水平：U。

## 7. 五维测试蓝图（只列覆盖范围，不出题）

| 维度 | 总分 | 内部分配与证据范围 |
|---|---:|---|
| 算法原理 | 20 | Hybrid A*/RS/运动基元与代价6；CNN/GRU/停止5；模仿与DAgger4；MPC/运动模型/碰撞5 |
| 项目架构 | 20 | 端到端数据流6；坐标/类型/时间/BEV契约5；模块所有权及安全辅助边界5；履带与轮式迁移4 |
| 代码实现 | 20 | 搜索/碰撞4；BEV与数据转换4；CNN张量/GRU/Stop Head6；训练/损失/checkpoint3；控制执行3 |
| 问题定位与实验设计 | 25 | 训练/实际输出失配6；固定参考与滚动执行6；DAgger覆盖/泛化5；感知/控制隔离4；身份、分母、余量与结果裁决4 |
| AI辅助开发与工程验证 | 15 | 定位文件/组织上下文4；提出有约束的修改指令4；选择回归与独立验收5；解释差异和剩余未知2 |

跨维度记录标签：Hybrid A*、BEV、CNN、GRU、DAgger、训练与损失、Stop Head、MPC、车辆模型、碰撞检测、评价指标。一个回答可以提供多类证据，但相同得分点只计一次。

正式测试时将范围拆成每轮1–2题，每题预先确定所属维度和分值，累计不超过该维度上限。基础覆盖后针对薄弱点追问；追问用于补足或修正同一得分点，不因题数多重复加分。结构图可以作为阅读地图，不将其当用户已掌握的证据。

## 8. 严格评分与交互规则

- 每个得分点分别记录：理论理解T、项目实现理解I、独立分析A；不因说出算法名称判定理解。
- 满分档：解释正确，能落到真实文件/符号、输入输出及调用链，并处理边界或给出可验证推断。
- 中档：原理基本正确，但不能对应当前实现，或关键条件/数据流不完整；通常该得分点40%–70%，根据预设评分项给分。
- 低档：只有名词、泛泛描述、依赖明显提示；通常1%–30%。错误或不会的项0分。
- 独立分析项依据其假设、证据和实验可区分性评分，不要求背文件名、行号或从零默写完整算法。允许查阅代码的环节会明确标为代码阅读；首次口述与查阅后证据分开记录。
- 不因使用AI扣分。评估是否能审查AI建议、发现越界改动、设计验证和解释结果。
- 回答前不给答案或提示；每轮等用户回答后继续。每轮先完成必要追问再讲评，避免解释污染尚未测试的同一能力点。
- 未覆盖记“未评估”，不假装已得0分；最终定分前补足五维覆盖，用户提前结束时只给暂定分与缺口。
- 结束交付：总分/100、五维得分、各模块“能独立分析/能结合实现解释/仅理论或表面/未知”分级，已掌握/表面/未知清单，代码阅读与故障定位评价，按证据制定下一阶段学习计划。

## 9. 本轮交付与后续使用

本文件为学习评估导航和证据地图，不修改项目事实、Spec、默认代码或历史实验结论。源码索引是可再生调查产物，不替代架构所有权文档，也不是所有动态调用已执行的证明。

正式测试尚未开始；没有公布试题或标准答案，没有对用户评分。后续提问前若文件SHA或模型/实验身份变化，只重读受影响节点，避免沿用过期实现。
