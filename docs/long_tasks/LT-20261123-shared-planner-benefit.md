# LT-20261123-shared-planner-benefit：三臂完整收益测试

状态：**完整完成**。2790测量回合、2790完整重放、552949控制转移及56637规划查询verified，退出0；当前B/C均不采用，保留旧A研究主线。任务T-155938。用户原话：“你来进行一个完整的测试流程，做好记录……过程中的测试由你来执行”。结果见docs/reviews/2026-11-23-shared-planner-benefit.md，不自动追加训练或同配方探索。

预检证据：9项定向测试、Spec检查、compileall通过；最终预检目录shared-benefit-final-preflight-20261123，15个10步入口回合及15个完整对应短回合重放verified。另以旧方案完整执行#34/#248，分别243/76步，与283/300归档逐例终态/误差/步数完全一致。正式任务不复用这些短测成绩。新210任务已实际构建并成功身份重建。

目的：决定当前共享模型是否值得继续采用。固定现有权重，不追加训练或依据测试结果选epoch。每个对照只变一件事：A→B换候选生成网络，B→C换选轨方式。原正式晋级失败模型仅作diagnostic_only仿真，不生成accepted.pt、不改默认配置。

## 输入与固定条件
- A：三份旧权重、position/reflection/continued/no_position四候选，风险头及条件触发/私有名义MPC预演/上一参考保留全部不变。
- B/C：coordinates/candidate.pt来自shared-neural-student-stratified-20261123；评分用shared-score-factorial-20261123/prefix-rank/candidate.pt。B/C加载同一份评分权重，B忽略其评分，轨迹指纹须等于原坐标权重。
- 历史300任务control seed0；新TaskSampler root seed2026112301，7场景各30、sample index100000起，按历史任务模板固定难度，T4多目标按离初态最近固定选目标，不运行专家、不按执行结果筛样。210新布局control seed0/1/2，930回合/臂、三臂2790测量回合。独立性针对新任务布局；不宣称新场景类别或新的训练重复。
- 同一实际传感器链、初态、目标、原MPC dt0.1/horizon10、每10控制步重新感知规划、600步上限、原位置/航向容差和零余量实体碰撞判分。0.2m余量另记。
- conda endtoend-parking：D:\conda\envs\endtoend-parking\python.exe，实测Torch2.13.0+cpu、1线程。无CUDA、CARLA或实物。根plan.json固定当前源码、模型、数据SHA；source-snapshot保存Python源文件。不触碰其他会话CUDA工作。

## 运行顺序
工作目录D:\program\endtoend Parking，PowerShell：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_planner_benefit.ps1 -PrecheckOnly
.\scripts\run_shared_planner_benefit.ps1
```

脚本顺序init→run→audit→summarize。审计独立复核每步动力学/碰撞/净空并完整重新感知/推理/选轨/控制重放全部2790回合。不得将重放计入测评分母。交付入口现默认使用有界IO适配；本次执行期脚本及Spec已按原SHA保存在source-snapshot。已完成目录不再启动恢复，复现使用新的Output目录，不改旧plan绕过版本检查。

## 资源、耗时和进度
- 预计4～9小时，依据此前1800回合约2小时17分以及新增全量重放估计；当前模型失败时可能较快结束，短预检另估算。测量与审计各自累计活动预算12小时，单CPU线程、内存预计低于4GB、磁盘预计0.5～2GB。不通过拆分规避授权；本次已明确授权整个测试。
- 输出runs/verification/shared-planner-benefit-20261123；plan.json、progress.json、units、report.json，audit/progress.json、independent-review.json、decision.json；run.log/audit.log/summarize.log。每个BEGIN/END对应原子单元，progress.completed单调到2790。
- 正常完成：脚本退出0，report.completed、independent-review.verified且两者count2790，decision.reviewed。质量不达标也是正常实验结果，不自动调参重跑。正常运行进度递增；Resume重新校验已完成前缀时会重建进度，原单元不重跑。

## 停止和恢复
在输出目录放STOP，最迟当前单元边界停止，保留完成产物；移走STOP后在代码/模型/数据身份完全相同且获本次恢复授权范围内显式执行：

```powershell
.\scripts\run_shared_planner_benefit.ps1 -Resume
```

不自动重试、不扩预算。技术异常先诊断；若需要新一轮小时级重跑按AGENTS另授权。源码变化不改旧plan SHA伪装恢复，使用新目录或原源码快照。禁止覆盖旧多网络、学生银行、旧独立验收及本任务原始单元；不修改旧正式晋级门槛。

## 验收及反馈文件
预设：到达>70%、碰撞<10%，相对A到达降低≤2个百分点、碰撞不增加；S4/S8逐seed同样检查。总规划均时和P95至少下降20%、超1秒比例不增加。效果与效率联合决定完整C、仅共享B或不采用当前实现；完整规则见NN-BENEFIT-004。不能用低训练loss、早失败时延、整体均值或参数减少替代闭环效果。按新布局父任务聚类bootstrap区间，控制seed重复不当独立布局；单次训练不能否定架构潜力。

完成后核验任务身份、SHA、完成清单、分母、重放及逐场景退化，反馈decision.json/report.json/independent-review.json和日志末尾；Agent编写中文审查报告、同步Spec状态及TRACE/worklog，并给人工Commit文稿。

## 执行中补充：Windows原子写入恢复
原测量在565和1125个已完成单元后分别因progress.json原子替换WinError5停止，均非模型/判分/身份失败。共享Delete监控不能完全消除外部占用。保留原冻结代码、模型、任务和计划，另加`experiments/shared_planner_benefit_io.py`对三处原子JSON写入本地导入做有界PermissionError重试，最多20次、约5秒，不重跑仿真、不改测量计时边界；永久拒绝仍失败。适配代码独立SHA绑定`io-adapter.json`原plan SHA，逐阶段输出`io-<stage>-<id>.json`记录重试事件。

适配三项定向测试通过；在已完成15单元预检目录验证run恢复、audit恢复及summarize。正式恢复前逐个SHA验证1125原单元并保存resume-review-2.json清单。此为用户已授权完整测试的同任务恢复，不另开训练/模型选型或小时级新作业。之后的恢复入口：

```powershell
.\scripts\resume_shared_planner_benefit_io.ps1
```

原`interruption.json`和日志保留历史异常，不凭它判当前完成状态；最终以完整report/independent-review/decision及完成清单为准。

## 实际完成证据与边界
测量活动13579.76秒，审计活动13770.09秒，合计约7.60小时，不含预检、诊断与收尾。原1125恢复前单元清单SHA全部保持；适配测量阶段和审计阶段各1次瞬时PermissionError重试成功，永久失败边界测试通过。本次无任务锁遗留、无accepted.pt、无默认模型替换。

首个新布局被10步入口预检复用，模型/阈值未据此选型；主分母固定210布局×3seed，另完整披露未预检209布局×3seed敏感性，结论相同。布局已消费，未来新模型不能再把它称为未调参新验收。当前版本不采用不等于共享架构理论无效；本次固定一份已训练模型，没有新增训练种子重复或GPU/实物测试。
