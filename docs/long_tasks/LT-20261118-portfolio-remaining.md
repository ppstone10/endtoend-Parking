# LT-20261118 · 学习选轨余留碰撞补强评测

目标是在保留上轮268次到达的前提下，将同300任务的碰撞从32次降到30次或更少。先分别隔离父风险触发分和切换所需风险差，再比较两项组合。固定已有感知、风险头、五候选、运动约束、原车位容差、600步、10步重规划、seed0和时间对齐 MPC。所有身份及SHA保存在新运行的 `plan.json`。

使用 `D:\program\endtoend Parking` 项目根目录和 `D:\conda\envs\endtoend-parking\python.exe`，CPU单线程。先诊断和定向筛查。只有定向筛查净减至少2次碰撞、到达数不下降，再启动同300验证。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_remaining --mode diagnosis --output runs/verification/portfolio-remaining-diagnosis-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_remaining --mode screen --trigger .55 --output runs/verification/portfolio-remaining-trigger055-screen-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_remaining --mode screen --gap .25 --output runs/verification/portfolio-remaining-gap025-screen-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_remaining --mode screen --trigger .55 --gap .25 --output runs/verification/portfolio-remaining-trigger055-gap025-screen-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_remaining --mode full --trigger .55 --gap .25 --output runs/verification/portfolio-remaining-trigger055-gap025-full-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_remaining_audit runs/verification/portfolio-remaining-trigger055-gap025-full-20261118 --screen runs/verification/portfolio-remaining-trigger055-gap025-screen-20261118
```

原300批次活动耗时约20分钟。诊断和定向筛查预估各5～10分钟，完整候选预估20～30分钟，受首次模型加载、场景比例与并行影响。诊断和筛查的活动预算各640秒，完整300为2200秒。内存包含原验证NPZ和冻结模型。输出目录互不覆盖，原 `portfolio-selection-full-20261118` 只读。

回合提交后输出索引和成败，`progress.json` 提供完成分母，退出0及 `report.json` 为 `completed` 表示完成。支持 Ctrl+C 或在相应根目录创建 `STOP`。恢复前核实进程已退出并移除该标记，再用同命令加 `--resume`。如果强制退出残留 `run.lock`，应先确认其中PID已退出，再移除该锁。已完成回合按摘要跳过，未提交回合新建尝试。完整结束后核对全300分母、已完成单元、输入摘要、定向相同任务结果、碰撞/到达/其他失败、分场景和计时。保留 `plan.json`、`report.json`、`independent-review.json` 及全部已提交单元。

## 已完成的阈值对照

同57任务，原25到达/32碰撞。仅降低触发线为26/31，仅降低风险差为25/32，组合为27/30。组合完整300为267/33，原268/32，否决。新结果保存在 `runs/verification/portfolio-remaining-trigger055-gap025-full-20261118`。

## 续用上一段网络轨迹的完整验证

状态为完整测评结束，独立复核通过。短测已在 `runs/verification/portfolio-remaining-previous-screen-20261118` 完整通过独立核验。40任务由8到达/32碰撞变14/26，全部原32碰撞均覆盖，恢复6条，8条原成功均保持。

唯一策略变量是第六候选，即上次实际跟踪的网络轨迹。仅在原0.65触发、原0.35间距与运动条件下未选出五候选替代时，才用当前MPC状态与感知重审第六候选，最多连续续用一个重规划周期。原选轨300、模型、训练数据、MPC和前一轮阈值产物保持不覆盖。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_previous_reference --full --output runs/verification/portfolio-remaining-previous-full-20261118
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_remaining_audit runs/verification/portfolio-remaining-previous-full-20261118 --screen runs/verification/portfolio-remaining-previous-screen-20261118
```

完整候选使用CPU单线程，活动耗时1220.08秒，校验和恢复口径同上。复核覆盖全部300回合、130份冻结文件与40条短测的结果复现。结果为274到达、26碰撞、0其他失败，达到至少268到达、至多30碰撞的门槛。原268个成功全部保持，6个原碰撞改为到达。6178次选轨中续用14次，选轨p95为220.50毫秒，20次超过1秒。完整回合与分场景数据见输出目录的 `report.json` 和 `independent-review.json`。

### 后续实验对照基线

已归档 `runs/baselines/portfolio-previous-reference-20261118.zip`，以274次到达、26次碰撞的同300任务为对照。归档包含已通过原计划SHA-256检查的全部130个输入、完整报告及逐回合存档，共736个归档文件和一份 `baseline-manifest.json`。归档SHA-256为 `23e1ea6f6762e74ea3887f60595b2571edca7984a5183a68e4e0d0a68c497622`。路径相对于项目根目录保存，复核使用项目规定的 `endtoend-parking` 环境。解包到隔离位置以保留工作树中的用户改动。

同一套方案使用冻结的候选轨迹网络与风险评分权重，选轨触发分0.65、所需风险差0.35，沿用原运动门槛，最多连续续用一个周期。执行使用时间对齐 MPC、600步上限、每10步重规划和seed0。原运行 `plan.json` 与归档清单可逐文件确认版本。后续按失败机制选取诊断与训练样本，评测沿用统一模型、统一选轨规则和统一 MPC，并分场景报告结果。
