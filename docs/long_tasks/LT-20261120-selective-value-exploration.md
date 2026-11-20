# 选择性长期收益有界探索

任务T-101406。状态：完整完成本次有界探索；累计预算计时4267秒，原默认基线未替换。用户本轮明确授权长任务探索，作为通常人工长跑分工的本次例外。仅Python仿真。结果与限制见[探索报告](../reviews/2026-11-20-selective-value-exploration.md)。下方命令是历史阶段及复现入口，已拒绝或停止的阶段不得当作已晋升方案。

- 目的：改进低短期风险下的候选选择；主要变量为评分输入表示（原30维对照与新增细粒度几何），三模型一致性规则固定，不用验证集搜索阈值。
- 冻结：原名义预演282/300到达、18碰撞；position/last.pt及原候选、0.65/0.35原门槛、MPC dt0.1/horizon10/replan10/max600/seed0、场景容差不变。训练使用portfolio-preference-labels-20261119的36父任务106时点600完整候选标签，不与val重合。运行plan.json保存输入与代码SHA。
- 资源与预算：CPU、torch单线程，预计20～80分钟，不确定性来自52项候选预演耗时；总累计计算预算5400秒，不自动扩展。先3个训练父任务短预检，原同类回放约每例3～32秒，新增候选特征提取可能增加数倍。准备阶段不启动小时级作业。
- 环境与工作目录：D:\program\endtoend Parking；D:\conda\envs\endtoend-parking，Python3.12。入口为experiments.portfolio_selective_value。
- 命令依赖：先测试，再preflight，再run，见下方可复制命令。9项定向测试通过；三个训练父任务预检约18秒，旧候选及特征精确匹配。数据增强外推约4分钟；实际52面板如获准入，按历史候选评测约10～40分钟，保留总上限。
- 输出：runs/verification/portfolio-selective-value-20261120；plan.json、execution.json、units、enriched.json、fit.json、screen.json。日志保存run.log；训练失败和回退均保留。
- 正常进度：逐父任务BEGIN/END，完成单元校验；完成标志为report.json明确completed或rejected及原因，不能只看退出0。
- 异常：Ctrl+C终止；校验后同命令恢复，跳过完成单元；身份漂移不得重写SHA，另建新目录。预算耗尽不自动续跑，保存已完成和未完成范围。
- 禁止覆盖：既有20261118/19基线、训练数据、权重、评测与诊断归档。默认运行入口不变。
- 验收：按父任务四折至少恢复3项、零原成功损失并优于原特征集成才做52项实际闭环；屏幕原成功不退、碰撞净下降且无新增其他失败才考虑全300。若不能满足则拒绝候选，记录可复用失败证据并在剩余预算内按证据继续。
- 反馈/复核：需plan、execution、fit、report与screen、完成单元及日志；Agent核对身份、分母、退出、逐任务回退、耗时和未完成范围。
- 校准重现入口修正：旧portfolio_selective_calibration保留冻结源码，其预算状态是嵌套目录。新复现使用portfolio_calibration_runner和新输出目录，模型/阈值方法不变，预算状态保存为普通文件并可恢复；不得在旧嵌套目录直接重跑。
- 方法参考：Deep Ensembles（NeurIPS2017）与SelectiveNet（ICML2019）仅提供集成/拒绝决策思路，不复制其实现或引用其安全保证；本实现沿用PyTorch，无新增外部依赖。
- 失败后的有界转向：若父任务准入拒绝，执行portfolio_recovery_witness，对#172固定25组短恢复参考做完整后续验证。只生成离线见证，不作在线规则；继承主探索execution已用秒数，仍共用5400秒累计上限。该方法沿用原车辆模型、原分支回放和原终止标准。
- 第二条评分探索：固定12组收益/损害阈值，只在内层训练父任务折选择；外层父任务独立验证。若外层至少恢复3项且零原成功损失，才做52实际面板，否则拒绝。继承恢复见证已用预算，累计上限不变。
- 第三条探索：若嵌套校准仍拒绝，固定原36训练父任务的起步时点，各加两条±0.15rad/s缓转参考，补72完整后续分支；原地转向可参评、静止仍排除，阈值仍嵌套训练。继承上阶段累计预算，估计新增5～15分钟，上限仍5400秒。仅训练域数据，不用验证标签调参。
- 候选覆盖的独立对照：原风险头能将#172成功参考评为0.0037，满足原0.65/0.35及平移门槛，故单独验证双向缓转最后后备候选，不依赖新评分器。仅原选轨仍用主轨迹且高风险时参评，每回合最多切换一次。先52面板，无回退、无其他失败且碰撞净降才允许全300。继承累计预算并额外预留40秒记入独立复验开销，不更改5400秒上限。候选参考为原地转向，真实MPC执行可平移；不是纯旋转控制律。
- 若出现低分候选仍侵入当前BEV占据格中心，追加独立感知否决对照：只否决新候选，不改变原风险阈值，不重新排序；固定间隙0。其52面板同样通过才可全量。此后保留结果，不无限扩展新门槛。
- 全量揭示格子面积语义缺口时，只允许一次物理修正：沿用MPC已有resolution/√2，并把新回退#53加入53项保护面板；保留停止现场与完成单元。不搜索任意距离。弱约束下无干预，或首次干预已满足强约束的单元，可按轨迹等价复用；其他必须重跑。仍共用5400秒上限，之后不增加新门槛。
- 剩余预算至少4分钟时，可对#172固定25参考补控制seed1/2的50分支，复用seed0已验证25分支。按原25分支约43秒的两倍样本并乘2估算约3分钟，仍共用5400秒上限；报告共同成功参考，不启动新策略。
- 余量内开销检查：同次选轨父轨迹的私有预演重复计算可缓存；只在状态/参考对象及名义模式相同且实时MPC未推进时复用，每次调用清空。8个代表回合交错原版/缓存版，逐步状态与指令一致才报告局部时延，不更改策略或重新宣称全量指标。仍继承累计上限。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -m unittest tests.test_portfolio_selective_value tests.test_portfolio_preference
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_selective_value runs/verification/portfolio-selective-value-20261120 --preflight
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_selective_value runs/verification/portfolio-selective-value-20261120
# 仅当上一阶段report.json为rejected：
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_recovery_witness runs/verification/portfolio-recovery-witness-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_selective_calibration runs/verification/portfolio-selective-calibration-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_reorientation_data runs/verification/portfolio-reorientation-data-20261120-v2
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_reorientation_screen runs/verification/portfolio-reorientation-screen-20261120
# 仅短测通过联合门槛且累计预算允许时：
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_reorientation_screen runs/verification/portfolio-reorientation-full-20261120 --previous runs/verification/portfolio-reorientation-screen-20261120 --screen runs/verification/portfolio-reorientation-screen-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_observed_clear_recovery runs/verification/portfolio-observed-clear-screen-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_cell_clear_recovery runs/verification/portfolio-cell-clear-screen-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_cell_clear_recovery runs/verification/portfolio-cell-clear-full-20261120 --previous runs/verification/portfolio-cell-clear-screen-20261120 --screen runs/verification/portfolio-cell-clear-screen-20261120
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_recovery_seed_audit runs/verification/portfolio-recovery-seed-audit-20261120
# 需要重新校准时使用新目录及路径修正入口，旧校准归档保持只读：
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_calibration_runner runs/verification/portfolio-selective-calibration-repro
& 'D:\conda\envs\endtoend-parking\python.exe' -X utf8 -u -m experiments.portfolio_cached_recovery runs/verification/portfolio-cached-recovery-20261120
```
