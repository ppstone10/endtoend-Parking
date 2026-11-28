# LT-20261120 · 感知参考保持联合评测

状态：**已完整完成并独立审核**。用户明确授权Agent代跑，原844回合、参数和6小时上限保持；活动耗时4330.45秒，评测/审计退出码均0，844单元与176163实际转移核验通过。seed0完整298/300到达、2碰撞，目标区域三seed基本门槛和保旧通过；严格0.2m余量仍未通过。见[正式报告](../reviews/2026-11-20-perceived-hold-joint-evaluation.md)。不重复启动本目录。

## 目的与唯一主要变量

比较原格面积恢复辅助基线与“首帧BEV规划成功后持续跟踪同一参考，规划失败则保持原策略”。主要变量是参考供给/保持方式。模型、风险头、原感知重试MPC、碰撞定义、原位置/航向容差、600步和10步重规划保持。

本方案是**感知规划辅助**，不是网络学习提升，不使用真值障碍规划。环境真值仅用于仿真判分和Agent后续独立审计。当前300项已用于开发，不是独立泛化集；不使用S9最终保留集。

## 冻结输入与参数

- 工作目录：`D:\program\endtoend Parking`。
- 唯一Python：`D:\conda\envs\endtoend-parking\python.exe`（conda `endtoend-parking`，Python3.12）。
- Git基线：`7272f92a0846cff0306b8d92880fabe80ae66859`，另含本任务未提交实验文件；真正执行身份以正式`plan.json`的逐文件SHA为准。提交但不改内容不会改变SHA。
- 数据、manifest、全部网络/风险头、车辆参数及原控制协议路径继承`runs/verification/portfolio-cell-clear-full-20261120/plan.json`，在正式计划中冻结。
- 感知规划：首帧完整BEV占据格外接圆`resolution/√2`，局部坐标，既有Hybrid A*，`collision_margin=0`、`max_planning_time_s=2`、`max_expansions=4000`；不读取任务/场景编号决定是否规划。
- 规划成功后保持原轨迹对象；每轮仍正常感知和执行原网络旁路推理。规划不可用则原策略精确保留。MPC及其感知重试机制不改。
- seed0全部300项两臂，seed1/2各61项S4/S8两臂：共422对、844回合。每个任务使用`control_seed + dataset_index`，与既有协议相同。
- 累计上限21600秒（6小时）；到限停止，不自动扩大。STOP/异常恢复继承已消费时间。

## 预计耗时和资源

预计1.5～3小时。依据：本轮S4保持50项约数分钟、S8保持11项约80秒，多种子对照单回合约1～21秒；正式有844回合，复杂其他场景可能产生规划超时与600步失败。按5～10秒/回合外推并预留校验/重试开销，CPU负载会改变2秒规划超时的触发，因此存在不确定性。

PyTorch固定单线程，CPU执行，不需要GPU；底层数值库可能使用自身线程。输入NPZ/权重文件合计约42.4MiB；进程峰值内存未采样，建议预留2GB以上。磁盘需容纳每回合状态、指令、参考NPZ和原子完成单元，建议预留1GB。

## 顺序命令

以下保留本次原启动命令供审计；**当前已完成，无需再次执行**。独立复现须新目录prepare，不能刷新/覆盖本目录身份。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
$parkingOutput = 'runs/verification/perceived-hold-joint-20261120'

& $parkingPython -X utf8 -m experiments.portfolio_perceived_hold_formal $parkingOutput --mode precheck
if ($LASTEXITCODE -ne 0) { throw '预检失败，停止；不要刷新旧计划SHA' }

Start-Transcript -Path (Join-Path $parkingOutput 'run.log') -Append
try {
    & $parkingPython -X utf8 -m experiments.portfolio_perceived_hold_formal $parkingOutput --mode run
    if ($LASTEXITCODE -ne 0) { throw '评测中断，保留现场并反馈日志' }
} finally {
    Stop-Transcript
}
```

如将来另做独立复现，须选择全新目录并显式prepare；不得覆盖本目录，或修改旧计划以绕过漂移检查。

## 输出、正常进度与完成标志

全部产物：`runs/verification/perceived-hold-joint-20261120/`。

- `plan.json`：844个固定回合与全部输入SHA；禁止修改。
- `run.log`：PowerShell完整运行记录；`progress.json`：completed/count。
- `execution.json`：累计耗时，不是模型检查点；本作业不训练、不生成新权重。
- `units/task-<index>-s<seed>-<method>/completed.json`：原子完成清单；其attempt中有`payload.pt`与`trajectory.npz`。
- 每个新回合应有`BEGIN`、`END`与成功/失败；恢复时有`SKIP VERIFIED`。候选碰撞本身是实验结果，不是程序异常。
- 正常结束：进程退出码0，`report.json.status=completed`、rows=844、完成清单=844。
- `formal_gate_passed`只是基本到达/碰撞/配对保旧的初步裁决，不代替Agent独立轨迹审核，也不证明0.2米余量、停稳或实时性通过。

## 停止、恢复与重跑

需要停止时，在另一PowerShell中写STOP；正常完成的单元保留，未完成attempt不计入分母。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
New-Item -ItemType File -Path 'runs/verification/perceived-hold-joint-20261120/STOP' -Force
```

异常后先反馈日志和错误，不自动重试或串行下一阶段。确定允许恢复后，在原代码/数据不变的前提下执行：

```powershell
Remove-Item -LiteralPath 'runs/verification/perceived-hold-joint-20261120/STOP' -ErrorAction SilentlyContinue
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -m experiments.portfolio_perceived_hold_formal runs/verification/perceived-hold-joint-20261120 --mode precheck
if ($LASTEXITCODE -ne 0) { throw '恢复预检失败，停止' }
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -m experiments.portfolio_perceived_hold_formal runs/verification/perceived-hold-joint-20261120 --mode run --resume
```

若强制结束留下`run.lock`，先读取其中PID并确认对应进程已结束，再删除该**单个文件**；不能在仍运行时清锁或启动重复作业。源码/输入SHA漂移、基线seed0不能精确复现、单元校验失败时停止，交Agent诊断，不改旧清单。预算到限也先反馈，不重置`execution.json`。

## 禁止覆盖

保留原名义预演282/18基线、格面积恢复283/17基线、本轮`portfolio-occupancy-filter-20261120`全部负结果与区域/种子对照、独立formal-smoke目录，以及当前正式计划和完成单元。不要改权重、容差、数据或冻结源码后继续旧作业。

## 完成后反馈与Agent验收

请反馈“完成/异常”和上述输出目录；至少保留`report.json`、`plan.json`、`run.log`、`execution.json`、`progress.json`及整个`units/`，不能只发一个汇总数。

Agent先核验作业身份、日志尾部、退出状态、844分母、单元SHA及NPZ完整性，再独立重建车辆状态与接触判分。按同一控制seed配对逐项检查原成功保持，分别统计seed0完整300及三seed的S4各50、S8各11，不合并分母掩盖场景回退。基本门槛为到达率>70%、碰撞率<10%、原成功逐项保持；余量侵入、其他失败、参考规划不可用和选轨耗时单列。当前0.2米余量尚未通过，控制全时延未完整记录，本作业不授予严格余量/实时或默认部署资格。任何下一阶段小时级任务另行交付。
