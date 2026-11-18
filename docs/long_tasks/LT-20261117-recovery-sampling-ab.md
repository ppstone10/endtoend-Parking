# LT-20261117 · 恢复选样修复配对续训

状态：用户授权Agent代跑的两臂训练及后续47任务定向筛查均已完成。各4轮/5836更新、退出0，原生last.stop0.5和冻结身份核验通过；control为25成功/22碰撞，repaired为22成功/24碰撞/1超时，修复组新增3成功但丢失6成功，不晋升、不自动扩大同配方。不是完整300任务结果。下列命令为本次已完成任务的历史入口，已有目录禁止重复运行。

## 目的与唯一主要变量

验证修复“按源索引取前N清空困难场景恢复监督”的数据缺陷能否降低纯网络闭环碰撞。两臂从同一位置编码last.pt只初始化模型权重，唯一主要变量为恢复样本选样；原始2400条、前/倒恢复各259条、总量2918均保持。禁止把软件/数据检查通过当作模型收益。

## 固定输入、代码与参数

- control：`runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz`。
- repaired：`runs/verification/recovery-sampling-repair-20261117-v3/train.npz`；2755条现有感知逐值复用，163条新选入来源重新感知；旧标签、目标、状态保持。S6恢复0→50、S8恢复0→21，全98条碰撞回溯保留。
- 两臂同val300：`runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz`；父模型`runs/training/spatial-encoding-ab-20261114/position/last.pt`，仅模型权重初始化，不恢复旧优化器。
- 版本以预检`report.json`的全部源码/配置/输入SHA为准；工作树含既有未提交内容，不要求或自动Git提交。预检完成后修改执行源码、配置或输入须重新核验，不能编辑SHA绕过。
- 预检报告：`runs/verification/recovery-sampling-preflight-20261117/report.json`，status必须ready_for_user_training。数据独立核验：`runs/verification/recovery-sampling-repair-20261117-v3/independent-review.json`。
- 同V2+二维位置编码、image/per_view_v2、H320/dt0.2、hidden128/base32/4heads、原生stop0.5。各4轮、batch2、Adam lr1e-4、seed20260827、固定teacher forcing0.2、梯度裁剪1；不加碰撞损失，不启用闭环选型。patience100避免提前结束。CPU单线程；每臂1459批/轮×4=5836更新。

## 环境、依赖与可复制命令

仅使用`D:\conda\envs\endtoend-parking\python.exe`，工作目录`D:\program\endtoend Parking`。先control后repaired，任一失败即停止，不自动重试或串联评测。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& '.\docs\long_tasks\LT-20261117-recovery-sampling-ab.ps1'
```

若本机仅因PowerShell执行策略阻止本地脚本，可在一次新进程中运行同一文件，不修改永久策略：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'D:\program\endtoend Parking\docs\long_tasks\LT-20261117-recovery-sampling-ab.ps1'
```

两条底层入口依次为：

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' -u scripts/train_recovery_sampling.py --arm control --preflight runs/verification/recovery-sampling-preflight-20261117/report.json
& 'D:\conda\envs\endtoend-parking\python.exe' -u scripts/train_recovery_sampling.py --arm repaired --preflight runs/verification/recovery-sampling-preflight-20261117/report.json
```

## 耗时与资源

预计两臂合计约3～5小时。依据同架构真实短预检约0.883秒/更新，11672更新约2.86小时，另加验证、读写与CPU负载不确定性。CPU单线程、batch2，内存主要为约1.5GB训练BEV及模型/验证/缓存，建议空余4～6GB；checkpoint和日志另保留数百MB空间。此为小时级任务，按AGENTS.md交用户执行，Agent没有启动正式训练。

## 输出、进度与成功标志

- 模型：`runs/training/recovery-sampling-ab-20261117/{control,repaired}/`。
- 日志：`runs/training/recovery-sampling-ab-20261117-logs/{control,repaired}.log`。
- 每100训练批输出实际loss进度，预计约1～2分钟一条；每轮结束有epoch汇总。数据加载/首批初始化允许短暂无输出。
- 每轮训练批结束后，还会对完整训练集和验证集计算自由滚动预测指标；因此最后一条训练批进度之后可能数分钟没有新行，此时不应仅凭控制台静默判为卡住。
- 每臂`exit.json`必须completed/0；history应恰有4轮；`last.pt`优化器step应5836；同父权重、stop0.5、输入身份均须复核。
- 比较原生`last.pt`，不用自动校准的`deployment.pt`或按val挑选的best.pt混淆主要变量。

## 异常、恢复与禁止覆盖

Ctrl+C停止后保留整个目录、最后日志、last.pt和exit.json。不要删除历史结果后伪装首次运行，不自动重跑；将产物交Agent核验后，由Agent准备新目录中的明确恢复配置。若control已完成、repaired尚未启动，可使用第二条底层入口单独启动repaired，不再运行control。

禁止覆盖全部原位置编码训练、300任务评测、探索/失败短试验、原数据及本次修复数据。入口拒绝已存在的正式输出；PS脚本拒绝已有日志。预检/输入漂移报错先反馈，不改文件绕过。

## 完成反馈与后续验收

反馈两臂`report.json`、`history.json`、`exit.json`、两份日志和两个last.pt路径。Agent先核任务身份、4轮分母、5836更新/有限值、输入/源码/父模型SHA与原生停止阈值，再做有界网络闭环复验。训练loss或开环ADE下降不构成碰撞收益；正式判断须同任务同seed同时成功增加、碰撞减少，列出S1～S8分场景及旧成功回退，目标仍为到达≥70%、碰撞≤10%。完整评测耗时另估，不在脚本中自动启动。

本次已核验产物：`runs/verification/recovery-sampling-training-review-20261117/report.json`；定向筛查及独立审查见`runs/verification/recovery-sampling-closed-loop-pilot-20261117/{report.json,independent-review.json}`。47任务为28个分层索引加全部S8及原10回退任务的并集，偏困难、单控制seed，不能与原300任务整体成功率直接比较。
