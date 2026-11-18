# 无人矿卡自动泊车项目全面诊断报告

- 诊断基准日期：2026-11-05。
- 文档整理日期：2026-11-06。
- 诊断代码基线：`ae999f1`（2026-11-05 检查时的 Git HEAD）。
- 状态：**仅完成诊断**。诊断未修改代码、模型、数据或实验结果；整理本文件也未重新运行实验或更新诊断结论。
- 本文件完整整理自本聊天上一轮诊断答复，作为该次检查的证据快照，不替代此后实验的正式报告。

## 1. 总体判断与检查范围

目前已有证据支持“训练目标与实际发出轨迹不一致、参考轨迹与控制执行不完全兼容、滚动重预测引入额外失败”这三类问题同时存在。**没有证据支持把主要原因归为网络层数或隐藏维度不足。**

2026-11-05 的诊断检查了当前源码、5 份实际 NPZ、最新 LT44 检查点及相关实验报告，并完成 76 项定向测试。历史全量实验没有重新运行。以下区分本轮实查、既有实验结果与待验证假设。

原始问题是：训练损失能够下降，测试场景到达率约 50%、碰撞率约 30%，多轮修改网络后没有明显改善。用户随后明确，这些数字为大概性能指标，诊断应以最新实验进展为准。

### 1.1 性能口径校准

约数不能代表目前所有实验分支：

| 实验条件 | 分母 | 位姿到达 | 实际碰撞 | 含义 |
|---|---:|---:|---:|---|
| 历史原生 E5 | 300 个验证任务 | 205，68.33% | 77，25.67% | 历史模型基线 |
| LT32 同模型原生分支 | 300 个验证任务 | 93，31.00% | 157，52.33% | 后续模型在该完整协议下的原生成绩 |
| LT32 几何辅助 strict 分支 | 同 300 个任务 | 287，95.67% | 0 | 包含真值几何、安全干预和控制改动，不能算网络自身能力 |
| 最新 LT44 accept | 8 个训练任务、32 个相关输入 | 静态联合合格为 16/32、14/32 | 未进行新闭环评测 | 两个 seed 均未通过，不能换算为车辆到达率 |

依据：[历史 E5 原始报告](../../runs/validation/live-20261018-170806/full/E5/report.json)、[LT32 报告](../../runs/verification/lt32-independent-review-20261028/report.json)、[LT44 复核](../../runs/verification/lt44-independent-review-20261031/review.md)。上述 300 条主要是 **val，不能统称独立 test 成绩**。

不同模型、输入版本、控制器与安全辅助条件的成绩不能混合比较。以上表格用于区分实验身份，不构成只有网络单一变量变化的因果对照。

## 2. 项目数据流图

```mermaid
flowchart TD
    A["参数化场景、任务、起点、候选目标"] --> B["任务级划分 train / val / test"]
    B --> C["专家规划：全局车辆中心位姿序列"]
    C --> D["机动比例、运动学、车体扫掠与端点审计"]
    A --> E["模拟 LiDAR"]
    A --> F["模拟相机：绘制已知目标区域"]
    E --> G["车辆局部系 BEV：占据 / 高度 / 密度"]
    F --> H["逐视角投影：target"]
    G --> I["融合五通道 BEV，添加 vehicle"]
    H --> I
    D --> J["NPZ：BEV、全局 goal/state/trajectory、mask、dt、元数据"]
    I --> J

    J --> K["训练：目标与标签转到样本起始车辆局部系"]
    K --> L["CNN + goal局部位姿 + v/omega"]
    L --> M["GRU 逐轨迹点解码"]
    M --> N["完整坐标头 B×320×3；停止头 B×320"]
    N --> O["模仿、停止、末端及可选几何损失"]

    P["在线当前车辆状态"] --> Q["重新采集 BEV，目标转当前局部系"]
    Q --> L
    N --> R["首次停止概率越阈，截出实际发出前缀"]
    R --> S["局部轨迹转全局"]
    S --> T["MPC：0.2s参考重采样至0.1s，消费H10窗口"]
    T --> U["v / omega → 差速车辆模型"]
    U --> V["实际车体扫掠碰撞与位置/航向到达判定"]
    V --> P
    V --> W["逐任务结果 → 到达率、碰撞率、分组统计"]
    X["可选：GT几何审查、专家回退、约束控制"] -.-> S
    X -.-> T
```

说明：训练和推理共用网络结构，但训练标签和损失只出现在离线分支。GT 几何辅助是可选实验条件，不是原生网络默认能力；图中主控制接口为当前默认履带差速链路。

## 3. 数据生成诊断

### 3.1 已检查内容

当前生成器会检查请求机动比例、运动学、起终点及碰撞证据，并在失败后保持场景、类型和难度重采。它比“规划成功就直接保存”严格。

不过，构建器显式排除了部分专家不支持的任务单元，因此数据集代表的是**当前专家可生成的任务分布**；困难任务的失败重采也可能改变同一单元内部的几何难度分布。不能将数据集结果外推为全部矿区泊车任务能力。

代码依据：[生成器](../../dataset/generator.py) 的 `_generate_task`、`_resolve_goal`；[任务准入与重采](../../dataset/build.py) 的 `_EXPERT_UNREACHABLE_CELLS`、`build_task_plan`、`generate_with_retries`。

### 3.2 有执行证据的问题

**标签几何安全不等于当前 MPC 能安全执行标签。**既有 LT34 八例中，教师参考全部满足接触及 0.2 m 余量检查，车辆也全部到达，但原 MPC 在其中两例累计产生 19 个余量侵入控制步。

这将问题定位到安全参考与执行之间的兼容性，不能直接解释为网络容量问题。依据：[LT34 复核](../../runs/verification/lt34-independent-review-20261028/review.md)。

### 3.3 尚不能确认的内容

尚未完整量化失败重采对实际几何难度的选择偏差，也未证明所有几何安全标签均可被当前控制器按同样余量稳定执行。专家搜索失败不等于任务在物理上无解。

## 4. 训练标签与数据划分诊断

### 4.1 实际数据检查

| 数据 | 样本数 / 唯一任务数 | 场景 | BEV 分辨率 |
|---|---:|---|---:|
| 原始 train | 2400 / 2400 | S1–S6、S8 | 0.25 m |
| 原始 val | 300 / 300 | 同上七场景 | 0.25 m |
| 原始 test | 300 / 300 | 仅 S9 | 0.5 m |
| 修复输入后的 train | 2918 / 2400 | 原任务加恢复状态 | 0.25 m |

本轮直接读取的 5 份 NPZ 为：

- `data/task_dataset/tracked_pivot_v8_3000/train.npz`。
- `data/task_dataset/tracked_pivot_v8_3000/val.npz`。
- `data/task_dataset/tracked_pivot_v8_3000/test.npz`。
- `runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz`。
- `runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz`。

三个原始 split 的任务 ID 两两无交集；恢复训练集与对应 val 也无任务 ID 交集，518 条恢复样本的源任务均属于原始 train。已检查标签全部有限、mask 为连续前缀，起终点误差处于浮点精度范围，没有发现整体错位或错误补零截断。

原始 train 的最大有效轨迹长度为 303 点，val 为 297 点，test 为 261 点；本次检查的 H320 模型能够容纳这些标签。

### 4.2 已确认的覆盖限制

原始 2400 个训练输入的 `v/omega` 全为零，运动状态覆盖依赖恢复样本。518 条恢复样本分布如下：

| 场景 | 恢复样本数 |
|---|---:|
| S1 | 179 |
| S2 | 111 |
| S3 | 123 |
| S4 | 21 |
| S5 | 84 |
| S6 | 0 |
| S8 | 0 |
| 合计 | 518 |

S6、S8 没有新增恢复样本，是当前数据覆盖事实；是否足以解释相应闭环失败，仍需访问状态对照。

S9 同时改变场景和米/像素尺度，无法只用其成绩判断“新场景泛化”。任务 ID 不重叠也不能排除几何近重复、共享布局以及反复使用 val 带来的选型偏差；这些尚未做完整量化。

代码依据：[任务划分](../../dataset/splits.py) 的 `split_tasks`；[训练 batch 准备](../../training/data.py) 的 `prepare_batches`。

## 5. BEV 与轨迹坐标关系诊断

### 5.1 当前坐标约定与实查结果

车辆中心局部系中，`x` 向前、`y` 向左，yaw 使用弧度。世界坐标到局部坐标的变换为：

\[
x_l=\cos\psi(x_w-x_0)+\sin\psi(y_w-y_0)
\]

\[
y_l=-\sin\psi(x_w-x_0)+\cos\psi(y_w-y_0)
\]

局部航向为世界航向与车辆航向之差的周期归一化值。栅格索引为：

\[
row=\lfloor(front-x_l)/r\rfloor,\qquad
col=\lfloor(y_l+right)/r\rfloor
\]

训练标签、LiDAR 投影、目标栅格及运行时逆变换的方向一致。本轮对 1000 个点做往返检查，最大位置误差约为 \(1.91\times10^{-6}\) m，最大周期航向误差约为 \(6.52\times10^{-7}\) rad，未发现整体旋转、镜像或平移错误。

代码依据：[训练转换](../../training/data.py) 的 `to_local`、[LiDAR 投影](../../sensor2bev/lidar_bev.py) 的 `_to_local` 和 `_project`、[目标栅格化](../../dataset/target_bev.py)、[运行时转换](../../runtime/sources.py) 的 `NetworkSource._to_local_goal` 和 `_to_global`。

### 5.2 已确认的尺度契约缺口

模型只接收 BEV 数值、目标和运动状态，没有显式分辨率输入；数据校验也没有绑定训练时的米/像素尺度。

原始 train/val 使用 40×40 m、0.25 m 分辨率，而 S9 test 使用 80×80 m、0.5 m 分辨率，两者张量均为 160×160。本轮验证了：0.25 m 数据训练的检查点可以通过人为构造的同形状 0.5 m 数据校验。

车辆轮廓通道可能提供间接尺度线索，因此不能据此断言模型必然失败，但这是明确的分布变化和校验缺口。代码依据：[数据校验](../../training/data.py) 的 `validate_model_dataset`。

### 5.3 感知边界与潜在问题

- 相机输入是已知目标区域的模拟绘制和反投影，尚不能代表真实图像车位识别。依据：[模拟相机](../../sim/sensor_camera.py)、[相机到 BEV](../../sensor2bev/camera_bev.py)。
- `forbidden=True, emits_points=False` 的悬崖参与碰撞判定，却不直接产生 LiDAR 障碍回波；网络只能依赖其他线索或场景先验。依据：[障碍语义](../../sim/obstacles.py)、[射线投射](../../sim/environment.py)。
- LiDAR 转换没有过滤 intensity 为零的未命中点；本轮单点探针确认，位于 ROI 内的未命中端点也会写入 occupancy。**其在当前正式数据中的影响数量未统计**，不能直接认定是主要碰撞来源。依据：[模拟 LiDAR](../../sim/sensor_sim.py)、[LiDAR 栅格投影](../../sensor2bev/lidar_bev.py)。

## 6. CNN+GRU 输入、输出与张量维度诊断

### 6.1 最新检查点的实际前向维度

检查对象为 LT44 的 `20261028-accept/update-0200.pt`。模型配置为：5 个 BEV 通道、H320、dt=0.2 s、hidden_dim=128、stop_threshold=0.5、image target、semantic height、per_view_v2 相机投影。

| 环节 | 张量 |
|---|---|
| 输入 | BEV `(B,5,160,160)`；goal `(B,3)`；state `(B,2)` |
| 三层步长卷积 | `(B,32,80,80)` → `(B,64,40,40)` → `(B,128,20,20)` |
| 池化、条件融合 | 场景 `(B,128)`；拼接 goal/state 后投影为 context `(B,128)` |
| GRUCell | 输入、隐藏态均为 `(B,128)` |
| 输出 | points `(B,320,3)`；stop logits `(B,320)` |

未发现张量维度错接。输出是**同一当前局部坐标系中的绝对位姿点**，不是逐点坐标增量；运行时变换与此相符。

### 6.2 GRU 的时间含义

GRU 沿未来轨迹点展开，每次预测都从当前 context 重新初始化，没有持续维护跨重规划的隐藏状态。它能建模轨迹点间依赖，但不能据此声称已建模跨 BEV 帧的时间一致性。

CNN 的全局平均池化是否损失关键空间信息，尚需受控实验，不能凭结构直接定罪，更不能据此直接提出增加层数或隐藏维度。

代码依据：[网络实现](../../model/variants.py) 的 `_ConditionedGRUDecoder`、`MineParkingNetV1`、`_VariableTrajectoryMixin.predict`。

## 7. 损失函数与训练过程诊断

### 7.1 专家末点与实际发出末点的索引不一致

普通轨迹损失、尾端损失、`terminal_pose_loss` 和常规 FDE 使用专家长度；实际推理则在第一个停止概率越阈处结束。这两个位置可能相距很远。专家有效前缀之外的坐标没有这些模仿项的直接监督。

LT30 已给出明确反例：专家长度 FDE 从 0.498 m 降至 0.319 m，但实际发出末点均距从 0.973 m 增至 1.695 m。**损失下降与实际输出变差可以同时成立。**

代码及实验依据：[末点损失](../../model/network.py) 的 `terminal_pose_loss`、[推理停止选择](../../model/variants.py) 的 `predict`、[开环指标](../../metrics/open_loop.py)、[LT30 证据](../../runs/verification/lt30-independent-review-20261027/review.md)。

直接监督缺失不等于相关后缀与训练完全无关：共享解码器仍可通过其他时刻和其他损失产生间接参数更新。该证据也不证明所有碰撞和未到达都由后缀造成。

### 7.2 航向周期与 raw 差值失配

航向损失默认使用 raw 差值，而标签转换和评测使用周期角。本轮发现修复训练集中有 40 条样本、43 段局部标签跨越 ±π。

合成探针中，物理上仅差 0.02 rad 的两个角，raw 平方损失约为 39.23，周期损失约为 0.0004。该数学失配可以确认；它对闭环失败的贡献尚未量化。

代码依据：[航向残差](../../model/network.py) 的 `_yaw_residual`、`loss_fn`，以及 [Trainer 默认配置](../../training/trainer.py) 的 `yaw_error_mode='raw'`。

### 7.3 训练循环与自由解码

训练循环正确调用了清梯度、反向传播、优化器更新，验证使用自由解码；没有发现“验证仍喂专家点”的错误。

普通训练仍保留 teacher forcing，而在线完全自由解码；这会形成反馈条件差异，但目前不能确定其贡献比例。依据：[训练循环](../../training/trainer.py) 的 `_batch_loss`、`_run_epoch`。

### 7.4 最新 LT44 不能简单归为旧损失问题

最新 LT44 已针对实际输出增加监督，因此不能把它简单归为“仍只有旧损失”。但其停止修正在无安全合格窗口时明确为零，实际末点索引又采用离散选择；坐标与停止的联合学习仍未稳定。

两个 seed 固定坐标后，即使由诊断者理想选停，也最多只有 **6/8 起点**合格，说明只调停止阈值无法解决全部失败。

代码及实验依据：[最新目标实现](../../scripts/accepted_native_objectives.py) 的 `acceptance_stop_loss`、`objective`，[实际末点损失](../../scripts/native_output_objectives.py) 的 `native_pose_loss`，[LT44 复核](../../runs/verification/lt44-independent-review-20261031/review.md)。

## 8. 碰撞检测几何诊断

### 8.1 正式主链路

当前正式碰撞器使用居中矩形，圆形采用圆—矩形距离检查，矩形采用分离轴，多边形检查包含关系和边相交。扫掠采样密度同时考虑平移与最远角点的旋转位移，包含起终姿态。

未发现正式链路仅检查中心或四角的问题。代码依据：[碰撞器](../../planner/collision.py) 的 `RectangleFootprintCollisionChecker`、[几何实现](../../sim/footprint.py) 的 `rectangle_pose_is_free`。

### 8.2 必须分开的安全口径

- 实际碰撞通常使用 **0 m 余量**；规划及安全验收使用 **0.2 m 余量**。因此零碰撞不代表余量合格。
- 扫掠采用约 0.1 m 分辨率离散检查，并非解析连续碰撞证明。极窄擦碰是否漏检，需要分辨率收敛或独立几何对照；目前没有证据证明它造成了现有主要失败。

离散运动检查的这一限制也见 [OMPL 官方说明](https://ompl.kavrakilab.org/stateValidation.html)。

### 8.3 已复现的旧回退分支缺陷

未注入完整检查器时，四角检查会漏掉完全位于车体内部的小障碍。本轮合成场景中，四角检查未报碰撞，完整矩形检查报碰撞。

**正式数据集评测已注入完整检查器，不能用该回退缺陷解释全部历史成绩。**代码依据：[引擎回退入口](../../runtime/engine.py) 的 `_check_collision`、[正式评测检查器注入](../../experiments/closed_loop_evaluation.py)。

## 9. MPC 与神经网络接口诊断

### 9.1 基本接口一致

主链路将全局位姿参考从 0.2 s 插值至 0.1 s，航向使用 sin/cos 插值；控制器输出 `v/omega`，其预测方程与差速仿真模型一致。没有发现米/像素、度/弧度或 `v/omega` 顺序错接。

### 9.2 已确认的实现属性与待归因问题

默认 MPC：

- 代价中没有障碍物或完整车体约束。
- CEM 返回精英控制序列的均值，没有保证它是已采样最佳解。
- 换入新轨迹对象时重置参考进度，但保留控制热启动。
- 新参考首次按全局最近 XY 点定位，随后强制单调推进。

这些是源码事实；哪一项导致某次失败，仍需同状态分叉验证。代码依据：[MPC 实现](../../controller/mpc.py) 的 `compute`、`_align_dt`、`_advance_progress`、`_solve`、`_batch_cost`。

### 9.3 滚动重预测带来额外失败的既有证据

既有 LT35 对照已证明问题不止单帧预测：同八任务，教师固定参考 8/8 到达，网络固定首次参考 7/8，正常滚动重预测仅 4/8。新增三次失败均转为碰撞。

它支持“参考更新相关回退存在”，但尚未分离访问状态覆盖、参考变化与控制器近似求解各自的贡献。依据：[LT35 对照](../../runs/verification/lt35-independent-review-20261028/review.md)。

### 9.4 本轮复现的训练期闭环选型接口缺陷

训练期间 `ClosedLoopSelector` 从模型读取 `model_config`，普通 Trainer 却没有把它挂到模型上，感知工厂因而按缺省构造 image target。对 geometry 模型，得到的输入与声明冲突；训练后排序入口则显式补了该属性。

本轮探针确认：按普通构建方式得到的模型没有 `model_config` 属性；模型声明 geometry，而缺省工厂生成 image 管道，当前投影契约检查会拒绝该组合。

该问题影响特定选型路径，尚未重算历史受影响程度。代码依据：[选型入口](../../training/closed_loop_selection.py) 的 `ClosedLoopSelector.evaluate` 与 `select_best_checkpoint`、[Trainer 构造](../../training/trainer.py)、[感知组件工厂](../../dataset/components.py)。

## 10. 到达率与碰撞率统计诊断

### 10.1 基本公式与判定顺序

\[
到达率=\frac{成功回合数}{纳入汇总的回合数},\qquad
碰撞率=\frac{发生实际碰撞的回合数}{纳入汇总的回合数}
\]

引擎先检查碰撞再检查到达，碰撞回合不会同时记成功。成功要求位置、航向同时进入目标各自容差。

代码依据：[聚合](../../metrics/evaluation.py) 的 `summarize`、[到达判定](../../runtime/termination.py) 的 `TerminalChecker.reached`、[引擎执行顺序](../../runtime/engine.py) 的 `run` 和 `_build_result`。

### 10.2 已确认的口径限制与实现风险

1. 到达判据不检查速度、角速度或持续保持时间，因此当前成绩是**位姿到达率**，尚非停稳完成率。
2. `validation_matrix` 遇到任务复原失败会跳过，比例按剩余回合计算；闭环选型也存在跳过行为。历史 E5 报告的复原失败数为零，故该基线未受此项影响，但其他报告必须核对请求分母与实际分母。依据：[验证矩阵](../../experiments/validation_matrix.py) 的 `run_validation_experiment`、[闭环选型](../../training/closed_loop_selection.py) 的 `_ensure_episodes`。
3. T5 当前评测明确没有注入动态事件，不能当动态避障结果。依据：[数据集闭环评测](../../experiments/closed_loop_evaluation.py) 的 `dynamic_event_applied=False` 和 `dynamic_events_applied=False`。
4. 常规 ADE 按有效点平均，长轨迹权重更大；FDE 按专家长度取点。它们都不能替代原生输出及真实闭环验收。依据：[开环指标](../../metrics/open_loop.py)。
5. 32 个沿程输入来自 8 个任务，不能当作 32 个独立任务；双 seed 也不会增加任务多样性。

“到达”“停车”“安全”和“泛化”必须分别定义，不能用其中一个数字代替其余条件。

## 11. 研究对象与最新轮式进展

**默认网络—MPC 链路仍是允许原地旋转的履带差速模型。**最新轮式矿卡工作停留在教师覆盖与规划验证阶段，尚无新轮式训练 NPZ 和网络闭环基线。

原 LT46 为 2446/2700 联合通过；后续定向修复恢复了部分任务，但未形成新版本全量正式成绩。履带结果不能直接认作轮式矿卡结果。

依据：[默认履带配置](../../configs/vehicles/tracked_drill_rig.json)、[差速车辆模型](../../sim/vehicle_model.py)、[独立轮式研究配置](../../configs/vehicles/wheeled_research_v1.json)、[轮式最新状态](2026-11-04-wheeled-full-coverage-acceptance.md)。

## 12. 按严重程度排序的排查清单

以下为验证问题，不是未经验证的改法；优先级表示调查顺序，不等于每一项都已被证明是主要根因。

| 优先级 | 排查项 | 已有证据 | 仍需实验回答 |
|---|---|---|---|
| P0 | 明确履带/轮式、权重、输入版本和评测分母 | 当前存在多套不同条件 | 最终研究主线对应哪套统一基线 |
| P0 | 原生停止与坐标联合失配 | LT30、LT42–44 均有直接反例 | 冻结坐标后，停止头能否同时保持全部有窗口输入；无窗口输入为何学不出安全坐标 |
| P0 | 安全参考到实际执行的缺口 | 教师安全但 MPC 侵入余量；安全参考也出现实际碰撞 | 固定同一状态和参考，分离参考时序、消费窗口、求解近似的作用 |
| P1 | 滚动更新相关回退 | 固定成功、滚动失败的配对证据 | 首次分歧前状态固定后，新参考质量与控制上下文各贡献多少 |
| P1 | S9 的尺度与场景混杂 | 实际 0.25→0.5 m，校验未绑定尺度 | 保持物理场景不变时，单独改变栅格尺度会造成多大退化 |
| P1 | 周期航向与 raw 损失失配 | 数学反例及真实标签跨界 | 跨界样本是否集中贡献航向错误和闭环失败 |
| P1 | 恢复数据与访问状态覆盖 | S6/S8 无新增恢复样本 | 失败访问状态相对训练分布偏离多少；现有恢复策略是否覆盖关键状态 |
| P2 | 感知可观测性与输入契约 | 隐形禁区、未命中点入占据、选型配置丢失 | 各问题在正式样本中实际出现多少，影响哪些失败 |
| P2 | 碰撞离散精度与停稳口径 | 离散加密、未检查停稳 | 独立高精度几何是否改变碰撞判断；到达后能否稳定停车 |
| P2 | 泛化和统计稳定性 | val 被多轮开发使用，小样本高度相关 | 冻结最终方案后，在独立任务、布局及多 seed 下能否复现 |

访问状态分布偏移是模仿学习中有成熟依据的机制，但在本项目中仍应以配对实验定位，不能直接当作唯一根因。参考：[Ross 等，DAgger，AISTATS 2011 原始论文](https://proceedings.mlr.press/v15/ross11a.html)。

## 13. 验证记录与结论边界

### 13.1 已执行的验证

全部 Python 检查使用指定环境 `D:\conda\envs\endtoend-parking\python.exe`，并使用 `-B` 避免生成字节码。

首批命令：

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' -B -m unittest tests.test_model_variants tests.test_sensor2bev tests.test_splits tests.test_mpc tests.test_angular_training_loss tests.test_camera_visibility tests.test_stop_calibration tests.test_accepted_native_stopping
```

首批共 63 项，6 项因沙箱临时目录权限报错。通过内存中的测试运行入口将 `tempfile.tempdir` 指向允许写入的目录，仅复查这 6 项，全部通过；未修改测试文件或生产代码。复查项为：

- `tests.test_angular_training_loss.AngularLossTests.test_trainer_routes_all_three_losses_and_resume_rejects_mode_change`。
- `tests.test_stop_calibration.TestStopCalibration.test_writes_deployment_checkpoint_without_mutating_source`。
- `tests.test_accepted_native_stopping.AcceptedStudyTests.test_authorization_before_optimizer_and_output`。
- `tests.test_accepted_native_stopping.AcceptedStudyTests.test_prepared_identity_drift_and_overwrite_rejected`。
- `tests.test_accepted_native_stopping.AcceptedStudyTests.test_incomplete_fit_kept_and_never_resumed`。
- `tests.test_accepted_native_stopping.AcceptedStudyTests.test_synthetic_fit_inspect_roundtrip_rejects_rehashed_checkpoint_identity`。

补充命令共 13 项，全部通过：

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' -B -m unittest tests.test_planner.TestHybridAStarPlanner.test_full_footprint_rejects_obstacle_inside_vehicle_not_at_corners tests.test_planner.TestHybridAStarPlanner.test_rotation_sweep_rejects_obstacle_missed_by_endpoint_poses tests.test_runtime.TestClosedLoopEngine.test_injected_collision_checker_detects_swept_tunneling tests.test_runtime.TestTerminalChecker tests.test_runtime.TestNetworkSourcePlumbing tests.test_open_loop_metrics tests.test_closed_loop_evaluation
```

合计 **76 个不同的定向测试项通过**。另完成以下只读或内存探针：

- 5 份 NPZ 的任务身份、恢复血统、mask、有限标签、起终点及 BEV 元数据审计。
- 1000 个点的局部/全局坐标往返检查。
- raw 与 wrapped 航向损失的边界反例。
- 未命中 LiDAR 端点写入 occupancy 的单点探针。
- 最新 LT44 检查点真实前向维度检查。
- 两个 LT44 accept 最终预测数组的原生首次阈值长度独立重算，与保存报告一致。
- 同张量形状、不同 BEV 米/像素尺度仍通过数据校验的探针。
- 训练期闭环选型丢失模型输入配置的探针。
- 四角回退碰撞检查漏检车体内部障碍的探针。
- 相关正式报告的身份与聚合数量读取核对。

### 13.2 未执行与不能确认的内容

本次未重新生成全量数据、重新训练模型、重跑完整闭环主表，也没有重新核验所有历史产物的全部哈希。历史控制执行和几何归因采用对应正式报告与已有独立复核记录，不能称作本轮重新完成了全量执行认证。

这些结果支持上述实现判断，**不代表全量闭环已重新验收**。模型容量不足、单一梯度冲突或某一个控制参数是主因，目前均无法确认。

本报告没有直接提出增加网络层数、增加隐藏维度、扩大训练轮数或无证据扫参。后续应先通过清单中的受控实验缩小根因，再决定是否修改网络、训练目标、数据覆盖或控制接口。
