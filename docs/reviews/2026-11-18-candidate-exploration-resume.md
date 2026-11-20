# 泊车候选探索恢复记录

[2026-11-19 阶段收尾](2026-11-19-portfolio-closeout.md)汇总了完整闭环的推荐版本、验收范围和复现入口。

任务编号 T-111852。以下入口在项目根目录用 `D:\conda\envs\endtoend-parking\python.exe` 执行。过程见[当天探索记录](../traces/2026-11-18.md)。

## 如何暂停和恢复

可用 Ctrl+C 停止命令。每个任务有独立的 `units/task-*/completed.json`，只有产物全部写出并完成摘要核验才提交。原输入、模型、任务顺序和预算位于 `plan.json`。统一用原命令加 `--resume`，会核对原计划并跳过已完成任务。未完成任务保留旧尝试，重新生成一个尝试目录。

如果曾强制关闭进程，根目录可能保留 `run.lock`。先用 `Get-Process -Id <run.lock 内 pid>` 核实对应执行进程已结束，再移除这个精确路径的锁文件。仍在运行时保持锁文件。代码或输入发生变化时为新实验选择新输出目录，保留旧目录复核。

## 入口

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.candidate_portfolio_study --output runs/verification/portfolio-coverage-20261118 --per-scene 4 --seconds 750 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.reflected_prediction_study --output runs/verification/reflected-prediction-seed0-20261118-v3 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.reflected_prediction_study --seed 1 --output runs/verification/reflected-prediction-seed1-20261118 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.reflected_prediction_holdout --panel runs/verification/reflection-disjoint-panel-20261118.json --output runs/verification/reflected-prediction-holdout-20261118 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_risk_collection --output runs/verification/portfolio-risk-data-20261118 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_selection_study --risk runs/verification/portfolio-risk-fit-20261118 --training-data runs/verification/portfolio-risk-data-20261118/data.json --output runs/verification/portfolio-selection-seed0-20261118 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_selection_study --seed 1 --risk runs/verification/portfolio-risk-fit-20261118 --training-data runs/verification/portfolio-risk-data-20261118/data.json --output runs/verification/portfolio-selection-seed1-20261118 --resume
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_selection_holdout --panel runs/verification/reflection-disjoint-panel-20261118.json --risk runs/verification/portfolio-risk-fit-20261118 --training-data runs/verification/portfolio-risk-data-20261118/data.json --output runs/verification/portfolio-selection-holdout-20261118 --resume
```

已有16个候选覆盖回合已通过真实恢复复验。8个父策略碰撞回合中，4个存在同状态可完成的网络替代，保持全程0.2米规划余量的完成分支有0个。该次发现集不参与验证指标。固定47任务的独立反射评测另存于第二条命令的目录。

24个来源任务的风险样本按任务做4折留出。124个观察中危险选择从15降到6，安全窗口新增危险0。拟合入口为 `python -m experiments.portfolio_risk_ranker --data runs/verification/portfolio-risk-data-20261118/data.json --output runs/verification/portfolio-risk-fit-20261118`，正常执行数秒，恢复演算应创建新版本的输出目录。该离线观察与实际完整回合的指标分开。

阶段验收已完成并停止。学习选轨固定47任务seed0由27到达/20碰撞变37/10，seed1由35/12变38/9。不重叠48任务由24/24变31/17。seed0和不重叠面板各达到至少净减6次碰撞、到达不降和困难场景到达不降的门槛。seed1方向一致、幅度低于6次。原47与复验48不重复，验证与风险训练父任务无重合，未启动完整300。独立审计在 `runs/verification/portfolio-selection-seed0-20261118/independent-review.json`。
