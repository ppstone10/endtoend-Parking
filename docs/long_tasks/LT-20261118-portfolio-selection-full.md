# LT-20261118 · 学习选轨完整300任务评测

用户已要求代跑本次完整评测。运行环境为 `D:\program\endtoend Parking` 项目根目录、`D:\conda\envs\endtoend-parking\python.exe`、PyTorch CPU 单线程。

唯一主要变量是风险网络是否从已冻结的候选池中选择轨迹。对照复用同控制器的300任务归档 `runs/verification/future-reference-full-20261118/seed-0-future.json`，包含242成功、58碰撞。原始未调整时间窗口的233成功、62碰撞另列。候选使用短测锁定的四个已有网络权重、反射路线及风险权重 `runs/verification/portfolio-risk-fit-20261118/ranker.pt`。归档协议为任务索引0～299、控制seed0加任务索引、600步、每10步更新轨迹、原车位容差、时间对齐MPC、无干预。全部版本与输入 SHA 由入口在 `plan.json` 保存并校验。

预检和正式入口如下。预检通过后执行第二条。输出目录各自独立，保留之前的47、48和300归档。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_selection_full --preflight --output runs/verification/portfolio-selection-full-preflight-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_selection_full --output runs/verification/portfolio-selection-full-20261118
```

短测单臂47～48任务约252～331秒，线性折算约27～35分钟，考虑场景比例、并发与 I/O 预估30～40分钟。预检和正式评测的活动上限分别为180及3300秒。预计 CPU 单线程，数个网络同时驻留，内存峰值取决于数据归档载入。

`progress.json` 记录完成数与最近任务，标准输出逐回合记录。所有正式单元保存至 `units/task-*/`，由 `completed.json` 指向已经校验的输出。完成标志是退出码0和最终 `report.json` 为 `completed` 且300行完整。阶段判定包括到达至少210、碰撞至多30，再按同协议对照核对到达保持、分场景、失败类型转换及重规划耗时。

Ctrl+C 或在正式输出根目录创建名为 `STOP` 的文件可中断当前回合。继续前，核实旧进程已退出并移除 `STOP`，运行原命令加 `--resume`。强制关闭后如果残留 `run.lock`，核验其中 PID 已结束后才可移除锁。恢复时按摘要跳过已完成回合，未提交单元重做并保留旧尝试。输入变化时必须另建输出目录。评测完成后需要保留正式目录的 `plan.json`、`report.json`、全部单元及独立复核。需要核对全部300任务、95条短测共同任务精确重现、数据和源码摘要、训练来源隔离、其他失败及耗时分布。

## 完成结果

正式评测退出码0，活动耗时1187.16秒。独立核验命令如下。

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_selection_full_audit runs/verification/portfolio-selection-full-20261118
```

经核验，300回合、95条短测共有任务精确复现、127个冻结文件摘要、训练隔离和6152条有效计时全部通过。正式候选268到达、32碰撞，对照242到达、58碰撞。恢复29个碰撞并到达，回退3个到达任务149、187、265，无振荡和其他失败。各场景到达数未下降。碰撞率由19.33%降到10.67%，距上限2次。p50/p95/p99选轨耗时约154/205/842毫秒，最大1536毫秒，9次超过1秒。

主报告与独立复核存放在 `runs/verification/portfolio-selection-full-20261118/{report.json,independent-review.json}`。正式计划、300个完成单元和原有短测均保留。
