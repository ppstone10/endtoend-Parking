# LT-20261122：共享神经规划阶段1消融及阶段2筛选

状态：**完整完成并独立核验**。用户明确授权Agent代跑本次1800回合，六组均完成300及formal=true审核，进程退出0，活动运行合计8248.26秒。选定实测drop-position_short，283到达/17碰撞且保持全部旧282成功；S4/S8碰撞门槛仍未通过。输出`runs/verification/shared-neural-ablation-20261122`，见[正式报告](../reviews/2026-11-22-shared-neural-ablation.md)。授权不外推后续训练或学生测评。准备任务T-180252；执行任务T-210053；契约见[Spec](../../spec/shared_neural_planner.md)。

## 目的与唯一主要变量

固定实际传感器输入生成过程、任务、车辆、控制seed、风险头、MPC和选轨门槛，只改变可用的神经轨迹候选集合。比较完整组合、逐一删除reflection/position_short/continued/no_position，以及仅保留position网络，共6组×300=1800回合。

所有组仍保留原条件启用及上一条网络轨迹机制，故`position-only`是单轨迹网络的同策略消融，不是移除风险头/预演后的裸网络基线。镜像复用主网络，不是第五份独立轨迹权重。完整组必须逐例复现冻结282到达/18碰撞，包括终态误差、步数、选择次数和MPC搜索计数，时延不要求相同。

## 固定输入、版本与参数

- 工作目录：`D:\program\endtoend Parking`。
- 唯一Python：`D:\conda\envs\endtoend-parking\python.exe`，conda环境`endtoend-parking`。
- 基线：`runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118/{plan,report}.json`及300个已完成单元。其139项原摘要必须保持；新增入口额外冻结当前必要源码及manifest，共142项。
- 数据：`runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz`，相邻`manifest.json`；全部300条，seed0+dataset_index。
- 轨迹权重：`runs/training/spatial-encoding-ab-20261114/position/last.pt`、同目录`control/last.pt`；`runs/training/recovery-sampling-ab-20261117/control/last.pt`；`runs/verification/kinematic-trajectory-short-20261118/positions.pt`。
- 风险权重：`runs/verification/portfolio-risk-fit-20261118/ranker.pt`。
- 输入：5通道image BEV、semantic高度、per_view_v2相机投影；轨迹dt=0.2秒、最多320点。网络输入局部goal(x,y,yaw)、状态(v,omega)，车辆尺寸固定沿用基线。
- MPC：原NominalPreviewMPC/感知重试控制；dt=0.1、H10、原CEM与感知重试参数；重规划每10控制步、上限600步；trigger=0.65、gap=0.35；CPU/PyTorch单线程。
- 不调用或构造A*。只构造与旧工厂完全一致的传感器子管道；环境真值只用于原闭环终态判分。候选输出与上一参考不做解析修补。
- 当前工作树含既有未提交研究代码；不能仅用git HEAD描述版本。每组`plan.json`冻结实际执行源码与输入/权重SHA，代码漂移会拒绝恢复。

## 可复制PowerShell命令（依次执行）

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_planner_ablation.ps1 -PrecheckOnly
```

预检退出码为0后，人工启动正式任务：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_planner_ablation.ps1
```

运行文件逐组执行和审计，最后生成`pruning-review.json`，任何组失败即停止，不自动重试。正式输出默认`runs/verification/shared-neural-ablation-20261122`；存在同名目录时首次运行会拒绝覆盖。

## 耗时与资源

- 冻结完整组300回合历史活动时间1231秒，约20.5分钟；6组线性上界参考约2.1小时，删候选通常降低推理量，但改变闭环步数。
- 本轮两任务共339控制步：完整组约11.1秒、删镜像约8.2秒；只用于检查路径和粗估，不能外推到所有困难任务。
- 建议预留**2～4小时**；机器负载/传感器和不同闭环步数有不确定性。每组累计活动预算10800秒是硬停止上限，不是预计耗时；耗尽后不自动扩展。
- CPU单线程，无GPU要求；内存建议预留约1～3GB（300任务归档及传感器/PyTorch，未测峰值），输出建议预留约1GB（实际取决于计时数组和失败尝试）。不要同时运行训练或别的性能测量。

## 输出、进度与成功标志

- 根目录：独立`console-*.log`、最终`pruning-review.json`。
- 每组：`plan.json`、`execution.json`、`progress.json`、`report.json`、`independent-review.json`；`units/task-*/attempt-*/payload.pt`及`completed.json`逐回合提交。
- 正常控制台为`BEGIN task-N`、`END task-N`及`success/collision/...`；恢复时`SKIP VERIFIED`。预检及每组起始摘要核验约数秒，无新进度不立即判故障。
- 成功必须六份`report.status=completed`、六份审计`status=verified,formal=true,count=300`，共1800个完整单元；完整组合仍282/18。最后pruning-review存在且可重新审核。
- 基本目标严格为到达率>70%、碰撞率<10%；筛小组合另要求逐例保住基线282个成功且碰撞不增。不能仅达基本门槛就称压缩无损。
- 推荐只来自已实测的六个集合。多个单独删臂都通过，不能把它们合并删除后直接训练；更多联合剪枝必须另准备custom完整配对计划。

## 中止、异常与恢复

- Ctrl+C中止当前进程；或在正在运行的组目录创建`STOP`空文件，下次预算检查会停止。已完成单元保留，未完成attempt不复用。
- 先反馈错误和日志尾部，由Agent诊断；确认文件/配置身份未变、仍有预算后，移除自己创建的STOP，再显式恢复：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_planner_ablation.ps1 -Resume
```

- `-Resume`核验每份原计划及已提交产物后跳过完成回合，不自动扩预算。代码/数据/权重SHA变化、缺文件、单位摘要错误或完整组不复现时停止；不能删改plan绕过校验。
- 进程被强杀可能留下`run.lock`：先确认原PID已退出，再反馈Agent核对锁；不要在原进程尚运行时删除锁或启动重复作业。
- 需要改代码/超预算重跑时另立计划、新输出目录；不把新版本续入本次冻结目录。

## 禁止覆盖

全部旧训练权重、验证数据、冻结基线、旧混合A*目录、本轮`shared-neural-preflight-final-20261122`与`shared-neural-architecture-smoke-20261122`都只读保留。后者是**未训练结构样机**，不用于正式学生测评。

## 完成后反馈与Agent验收

反馈根输出目录、控制台是否正常退出，以及`pruning-review.json`、各组`plan/report/independent-review.json`和控制台日志；全部units需要保留供核验。Agent先重核身份、完成状态、分母/摘要、逐例得失及分场景结果，再决定阶段2最终保留集合。

## 随后的阶段（本计划不启动）

1. 阶段2：按实测贡献和时延选择组合；如要联合删除多个候选，另作完整闭环复验。
2. 阶段3：四头结构与train父任务银行、严格0.2m实际保持执行审核、两阶段训练入口已完成有界预检；见[后续可运行计划](LT-20261122-shared-neural-student-pipeline.md)，尚未正式训练。离线教师仅原点前缀纠正停止，学生原生输出不得裁剪。
3. 阶段4：独立学生入口已通过两任务10步及完整重放短检；正式测评须坐标/评分内部筛选都通过。后续计划明确依赖和失败停止，不将结构样机视为已训练，不提前宣称学生达标。
