# 共享神经规划：实现与短预检

状态：**部分完成**。结构与阶段1运行入口已验证；正式消融、最终剪枝、真实蒸馏及学生正式闭环待分阶段证据。不替换旧默认模型。任务`T-180252`，契约见[Spec](../../spec/shared_neural_planner.md)，可运行交付见[阶段1长任务](../long_tasks/LT-20261122-shared-neural-ablation.md)。

## 当前实现

- `model/shared_planner.py`复用v2二维位置编码/U-Net/goal-state注意力，一次共享编码后由独立GRU头输出各自轨迹和停止logits；评分头读取共享上下文与学生候选自身，输出到达/碰撞概率，以固定效用`P(到达)-2P(碰撞)`选择原样一头。
- 输入/输出及采样保持原主模型约定，独立checkpoint schema不改变旧net-v2/Trainer。可以复制主模型编码层及各教师解码器，但合并不同编码器后**不能保持原教师映射**，需要重新训练。镜像头的初始化暂复制主头，镜像行为必须由对应神经教师输出监督学习。
- 在线模型不持有教师、不接地图或真值、不运行搜索/MPC候选预演。原MPC作为后续同协议控制器；学生训练和评分校准尚未运行。
- 阶段1独立入口保留原组合全部选轨与控制语义，只删候选并分项计时；只构造传感器，不构造旧工厂中未使用的HybridA*。剪枝工具拒绝短面板，并只推荐实测过的组合。

## 实际证据

所有Python命令均在指定conda环境执行。

- 新行为实现前：`python -m unittest tests.test_shared_neural_planner`因`model.shared_planner`不存在失败；实现后两模块合计**11测试通过**。覆盖一次编码、多头/评分梯度、独立选轨/首停、投影拒绝、检查点原样恢复、冻结条件启用/上一轨迹分支、删臂映射、无搜索感知工厂、严格联合门槛和禁止拼接消融。
- `python -m experiments.shared_planner_ablation check`：冻结基线300回合、282成功、142项身份检查通过；旧139项摘要均未改变。
- 短检：索引34和248，完整组合2回合、删镜像2回合。完整组合逐例精确复现原终态、步数、误差、全部选择计数和MPC搜索计数；两份独立审计均`verified,formal=false,count=2`。所选任务在原归档中覆盖全部候选及previous。

| 短检集合 | 到达/碰撞 | 实际控制步 | 活动耗时 | 规划平均/p95 |
|---|---:|---:|---:|---:|
| 完整组合 | 1/1 | 339 | 11.13秒 | 289.65/872.28ms |
| 删镜像 | 2/0 | 320 | 8.21秒 | 220.49/584.66ms |

删镜像在#34由碰撞变到达，是局部信号，**不能据此全局剪枝或报告成功率提升**。原#248由continued获益并保持。不同闭环步数导致计时分母不同，正式比较另见配对300回合。

- `scripts/run_shared_planner_ablation.ps1 -PrecheckOnly`实际通过；正式1800回合未启动。
- 继承的v2相关回归`python -m unittest tests.test_spatial_encoding`另9项通过；新增与相关回归共20项。新增Python入口`compileall`通过、该Spec检查通过、`git diff --check`通过。
- 结构真实输入短检：`python -m experiments.shared_planner_smoke --output runs/verification/shared-neural-architecture-smoke-20261122`。仅观察#248传感器BEV，不拟合；真实旧权重初始化、一次编码、有限输出、独立checkpoint恢复逐值一致。

| 结构成本 | 旧4份轨迹权重/5候选 | 暂定5头共享学生 |
|---|---:|---:|
| 参数量 | 2,705,552（另风险头361） | 1,259,318（已含内部评分） |
| 参数字节（float32） | 10,822,208（另风险头） | 5,037,272 |
| 单观测、5次重复网络均时 | 747.82ms（全候选） | 198.32ms（含内部评分） |

参数量约减少53.45%，全部候选网络计算约3.77倍提速。**不是正式实时性或闭环效果证明**：原组合仅按条件调用其他候选，短检主网络单次约127.9ms，可能低于学生每次计算全部头的198.3ms；模型评分头随机、未训练。真实整体时延还包含传感器、实际MPC和候选预演，不能将微基准直接外推。后续K可由阶段2证据减少。

## 产物与限制

- `runs/verification/shared-neural-preflight-final-20261122/{full,drop-reflection}`：冻结计划、逐任务单元、结果和审计。
- `runs/verification/shared-neural-architecture-smoke-20261122/{report.json,untrained-student.pt}`：结构样机；provenance明确`trained=false,closed_loop_qualified=false,score_head_random=true`。不得用于正式学生结果。
- 早期`shared-neural-preflight-20261122`是在审计加强前的中间版本，仅保留调试证据；以带`final`目录为本轮交付短检。
- 阶段3数据/训练与阶段4独立测评尚未具备真实执行证据。旧300为开发集，最终论文测试必须另有未调参留出；0.2m严格余量与到达/碰撞分别验收。
