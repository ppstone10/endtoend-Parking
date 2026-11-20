# Python 泊车闭环探索收尾

状态为已结束。以完整验证集的到达、碰撞、其他失败、分场景退化和选轨耗时综合比较，推荐冻结 **名义选轨预演版**（`nominal_preview`）作为本阶段的 Python 仿真基线。历次实验归档已保留。截至本次收尾，各候选评测目录的运行锁已释放。

## 推荐方案及证据

| 同协议 seed 0 | 到达 | 碰撞 | 其他失败 | 选轨 P95 |
|---|---:|---:|---:|---:|
| 续用上一段网络轨迹 | 274/300 | 26/300 | 0 | 220.50 ms |
| 感知重试 MPC | 281/300 | 19/300 | 0 | 235.14 ms |
| **名义选轨预演** | **282/300** | **18/300** | **0** | **227.00 ms** |
| 三轮收益选轨 | 282/300 | 17/300 | 1 次振荡 | 798.81 ms |

名义预演版到达率 94.0%、碰撞率 6.0%，达到完整 300 项的总体门槛（到达率至少 70%、碰撞率至多 10%）。相对感知重试 MPC，恢复 #50、#298，新增 #34 碰撞，上一方案原成功全部保持的门槛未通过。三轮收益版到达数相同，少 1 次碰撞，同时失去 11 项原成功并新增 1 次振荡，S6 碰撞从 4/44 增至 8/44。若验收要求相对其直接前序版本零原成功回退，已验证通过这一项的里程碑是 274 到达、26 碰撞的续用上一段轨迹版（保住上一版 268 项成功）。

| 场景 | 到达 | 碰撞 |
|---|---:|---:|
| S1 停车场 | 54/55 | 1/55 |
| S2 斜列车位 | 55/55 | 0/55 |
| S3 维修区 | 52/52 | 0/52 |
| S4 卸料区 | 39/50 | 11/50（22.0%） |
| S5 破碎站 | 33/33 | 0/33 |
| S6 装载面 | 40/44 | 4/44（9.1%） |
| S8 地磅 | 9/11 | 2/11（18.2%） |

按单场景碰撞率至多 10% 检查，S4 和 S8 仍超线。这 300 项覆盖上表 7 个场景，适用范围为 Python 仿真、控制 seed 0。S7、S9、CARLA 和实车不在这份评测内。选轨耗时来自同协议测量，实时调度需单独验收。

后续短测中，三秒监督单次换轨 77 到达/17 碰撞（94 项，丢 8 项原成功），最终到达监督 76/18（同 94 项，丢 9 项），多时点配对评分 39/22（61 项，冻结对照 43/18）。配对评分在全部 S8 的 11 项中将碰撞降到 1 次并保住原 9 项成功。在 S4 的 19 项困难组和 S6 的 14 项历史回归组分别新增净 3、净 1 次碰撞，整体未达到采用条件。

## 冻结组合

主网络是 `position/last.pt`，2D 正弦位置编码、图像目标通道、停止阈值 0.5。两种主权重的独立原入口同 300 项比较，`position` 为 233 到达、62 碰撞、5 振荡，`control` 为 137 到达、155 碰撞、8 振荡。94.0% 到达率来自下列完整组合。

| 组件 | 冻结文件或配置 |
|---|---|
| 主轨迹网络 | `runs/training/spatial-encoding-ab-20261114/position/last.pt` |
| 其他候选 | 主网络左右反射、`runs/verification/kinematic-trajectory-short-20261118/positions.pt`、`runs/training/recovery-sampling-ab-20261117/control/last.pt`、`runs/training/spatial-encoding-ab-20261114/control/last.pt` |
| 学习风险评分 | `runs/verification/portfolio-risk-fit-20261118/ranker.pt`，触发阈值 0.65，最小分差 0.35 |
| 轨迹与控制 | 原上一段网络轨迹可参评，选轨用名义 MPC 私有预演，执行用感知重试 MPC。控制周期 0.1 s，MPC 时域 10 步，每 10 步重规划，最多 600 步 |
| 验证输入 | `runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz`，控制 seed 0，任务与容差以冻结计划为准 |

全场景使用同一套网络、选轨参数和控制器。在线轨迹来自模拟点云和图像融合出的当前 BEV、车体状态、已知目标位姿与此前的网络轨迹。场景真值几何用于模拟传感器和离线判分。发布复现实验包时需同时归档上表产物和冻结计划，`runs/` 下的权重与评测归档由 Git 忽略。

## 归档与复现

- [完整报告](../../runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118/report.json)、[冻结计划和 SHA-256](../../runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118/plan.json)、[独立复核](../../runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118/independent-review.json)。收尾复核了 139 份冻结输入、300 个完成单元与 53 个短测的逐回合一致性。
- [原入口单网络配对](../../runs/verification/spatial-encoding-closed-loop-full-20261117/paired-review.json)、[三轮收益完整 300](../../runs/verification/portfolio-continuation-benefit-full-20261119/independent-review.json)、[两种单次换轨的同 94 项复核](../../runs/verification/portfolio-arrival-value-panel-20261119/independent-review.json)、[配对评分的 61 项复核](../../runs/verification/portfolio-preference-focus-20261119/independent-review.json)。
- [名义预演历史运行计划](../long_tasks/LT-20261118-portfolio-mpc-handoff.md)、[后续探索记录](../traces/2026-11-19.md)。因保护门槛中途停止的配对评分保留 17 个原批完成单元，另有 44 个定向完成单元。

需要重现实验时，在项目根目录用以下 PowerShell 命令选择一个新目录。首个命令的旧归档实际耗时约 20.5 分钟。已完成标准为 `report.json` 状态 `completed`、300 个任务单元齐全、独立审计通过。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingReplay = 'runs/verification/portfolio-mpc-handoff-nominal-preview-repro'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_mpc_handoff $parkingReplay --arm nominal_preview --full
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_mpc_handoff $parkingReplay --audit --screen runs/verification/portfolio-mpc-handoff-nominal-preview-screen-20261118
```
