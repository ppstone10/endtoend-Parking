# LT-20261118 · 感知触发的共享 MPC 对照

目标是相对冻结的同300任务274到达、26碰撞验证降碰撞。唯一主要变更是同一网络参考下的共享控制搜索。感知、网络权重、选轨阈值0.65和0.35、原MPC参数及随机流、每10步重规划、600步上限和seed0由冻结计划校验。每次求解先用原80采样，当前BEV的近障趋势满足条件时最多附加一次320采样。两条控制序列以近期余量、原追踪代价和运动量比较。

按依赖顺序执行。固定46面板含原全部26个撞例和20个成功对照。只有净减至少6次碰撞，且20个原成功全保持，才运行完整300。完整300要求至少274项到达、至多20项碰撞，同时逐任务、逐场景核对新增失败。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_mpc_retry runs/verification/portfolio-mpc-retry-screen-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_mpc_retry runs/verification/portfolio-mpc-retry-screen-20261118 --audit
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_mpc_retry runs/verification/portfolio-mpc-retry-full-20261118 --full
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_mpc_retry runs/verification/portfolio-mpc-retry-full-20261118 --audit
```

冻结基线位于 `runs/verification/portfolio-remaining-previous-full-20261118`，筛查面板来自 `runs/verification/portfolio-scene-diagnosis-20261118/diagnosis-plan.json`。运行使用CPU单线程，按先前300项活动1220秒及46项诊断估计，筛查约4～7分钟，完整300约22～32分钟。逐回合作业原子写入 `units/`，总进度见 `progress.json`。等待命令退出0，再检查 `report.json` 的 `completed`。独立复核从冻结摘要和逐回合存档重建汇总，完整批次还应核对与46项筛查的共同任务结果完全一致。

接收 Ctrl+C 或在输出目录创建 `STOP` 时，已提交单元保留。核实进程已退出并移除停止标记后，对相同命令另外传 `--resume`。强制退出残留的 `run.lock` 只有核实其PID已退出才可移除。改策略时用新目录。输出 `plan.json`、`report.json`、`independent-review.json`、`units/` 和 `execution.json` 用于确认身份、配对转移与实际搜索次数，不覆盖冻结基线。

## 已完成与核验

筛查46项用时239.53秒，由20到达、26碰撞变为34到达、12碰撞。完整300项用时1343.21秒，由274到达、26碰撞变为281到达、19碰撞，恢复14项且新增7次碰撞。两批次135份冻结文件、协议和选轨参数一致，短测全部46项在完整批次精确复现。`qualification.json` 记录总体门槛通过及逐回合变化。新增失败与选轨长尾仍影响候选采用。
