# LT-20261123：神经评分、停止修复与独立完整泊车

状态：**部分完成，按预设独立评分门槛停止**。用户明确授权的一次流程已完成四组开发对照、39拟合父任务102前缀认证（75合格、23父任务）、8轮停止修复及21独立父任务42查询审核。停止修复8轮均未过保护项，预先回退原坐标＋已通过开发的prefix-rank；独立结果到达17→19但碰撞3→6，未通过，不导出accepted.pt，也未启动21/300完整闭环。详见[实际报告](../reviews/2026-11-23-neural-three-step-results.md)。T-110957；禁止更换模型复试同批独立父任务或Resume绕过质量失败。

## 目的、分阶段唯一变量

保持BEV/车身状态/目标输入、网络生成空间坐标、原MPC/种子/物理判分。第一步评分四组消融已经完成，固定后续评分配置为native_prefix汇聚＋BCE/同查询排序（margin0.1、weight1）。第二步只研究NN停止头修复，编码器/GRU/坐标参数冻结；第三步用新父任务和完整泊车验收。综合结果属于评分与停止改进后的方法对比，不能单独归因共享编码器。

在线始终神经网络生成轨迹与停止点、内部神经评分、原样交MPC，不调用A*、标签oracle、几何修补或旧教师接管。离线从已生成NN点中选合格前缀只用于监督/诊断，正标签还必须实际MPC到达、无碰撞且完整车体0.2m净空通过。

## 固定输入、版本与参数

- 工作目录`D:\program\endtoend Parking`；conda `endtoend-parking`，唯一Python `D:\conda\envs\endtoend-parking\python.exe`；PyTorch2.13.0+cpu、float32、CPU单线程。执行期间不升级/替换此环境或切换CUDA后端，设备对照不混入本次结果。
- 原始根`runs/verification/shared-neural-student-stratified-20261123`，两套已审核112父任务银行及`coordinates/candidate.pt`（第5轮）。不使用未通过旧评分门槛的最低BCE模型作为新方案。
- 四组研究根`runs/verification/shared-score-factorial-20261123`，legacy+BCE逐轮复现旧结果。开发选中`prefix-rank/candidate.pt`第5轮：42固定参考查询选中到达23、碰撞2，相对固定初始化21/4；S4/S8非退化。仅开发资格，score_gate_passed仍false。
- 5通道image/semantic/per_view_v2、sine_2d、hidden128/base32/attention4；四头position/reflection/continued/no_position；原采样dt0.2/N320，原MPC dt0.1/H10、每10步重规划、每回合最多600步。
- 训练数据仍来自原train-balanced.npz及manifest；固定父任务分组，原112为7场景各13拟合/3留出。所有源码/数据/旧权重身份沿用源银行SHA，新模块与最终配置写入`pipeline-plan.json`；当前预检清单见研究根`three-step-pipeline-precheck-final.log`。
- 新输出根`runs/verification/shared-neural-three-step-20261123`，首次检查不存在。旧所有根、权重、审核、开发数据和预检均不覆盖。

## 已完成预检与已知限制

1. 四组评分对照完成，冻结轨迹身份保持，原基线精确复现；选中方案23/42、2/42是内部查询计数，不是正式泊车率。
2. 12个留出全失败查询中7个存在原NN安全目标前缀晚于原停止点，尚有坐标/几何问题，原因可重叠；这些留出查询不拟合。拟合组47失败查询、39父任务才是停止修复来源。
3. 最终两拟合父任务重放、7个前缀实际执行，6个合格，独立动力学/几何审核verified；完成银行Resume显示SKIP VERIFIED且报告SHA不变。停止单批预检loss0.1650，停止参数确实更新、坐标指纹不变、无权重导出。
4. 固定prefix-rank重拟合入口在原数据复现6轮23/2及所选epoch，证明后续重标注数据可接入相同固定配方；不能据此代替新候选的执行结果。
5. 新评分schema、原生停止掩码、排序梯度、冻结特征/坐标身份、独立分组与禁止验证数据拟合共12项定向测试，加原执行5项共17通过；compileall、Spec检查通过。新模型v2闭环20步及传感器/网络/物理重放verified、formal=false。
6. 21个独立父任务按场景每场景3个预先选定，均为未参与本轮学生拟合/调参的holdout父任务；另2个S4/S8入口预检不在21清单。最终2父任务4查询完整保持执行银行及独立审核通过。它们不是从未参与教师预训练的论文最终测试。

## 可复制命令与依赖顺序

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_neural_three_steps.ps1 -PrecheckOnly
# 正式命令由用户运行，或针对本计划明确授权Agent代跑后运行
.\scripts\run_shared_neural_three_steps.ps1
```

脚本严格串行：

1. 固定原银行/坐标模型与四组开发研究的对应关系、模型SHA、独立父任务清单、源码和预算，保存pipeline-plan及console日志。
2. `stop-repair-bank`：重放39个拟合父任务，还原47个失败查询的状态、BEV、原MPC快照及完整NN缓存；认证已有NN前缀，保存实际控制/状态，再独立审核。实际测试前缀最多188，合格数未知。
3. 合格拟合父任务至少8个时进入`stop-fit`：只更新原stop_head，8epochs、batch4、Adam1e-4、锚点权重0.1，重放冻结NN隐藏态与源缓存必须逐值一致。开发指标使用42学生查询的168候选：当前原生目标支撑39个，要求整体增加且原有支撑不丢、S4/S8不退化、坐标指纹不变。该分母与旧教师查询的92候选不同，不能直接比较比率。
4. 停止修复通过时，`relabelled-student-bank`重新对原112训练父任务采集改变后的原生候选并实际执行/audit，绝不套用旧停止位置的结果标签。`score-refit`只用固定prefix-rank配置，6epochs、batch4、lr1e-3、seed20261122，并核评分不改轨迹。
5. **开发阶段选型规则预先冻结**：若合格父任务不足8、停止修复质量未过或固定评分重拟合质量未过，保留原坐标＋开发已过门槛的prefix-rank。技术异常、来源漂移、预算中断必须停，不能伪装成质量回退。选择结果在独立数据产生前写`selected-model.json`，不允许看独立结果后换另一个模型重试。
6. `independent-score`：所选单个模型在预定21个新父任务访问状态生成候选，逐候选实际保持执行，约42查询/168候选，独立审核；同候选比较固定坐标模型原评分与新评分。须BCE改善、全局及S4/S8到达不降/碰撞不增；失败即停。该scope/schema原训练读取器拒绝，不得回灌。通过才导出新`accepted.pt`，score_gate_passed=true。
7. `small-closed-loop`：每场景3个固定开发任务，共21个完整泊车回合，允许最多600控制步，继而完整独立重放。预设筛选为到达率>70%、碰撞率<10%，S4/S8各至少2/3到达且零碰撞；此小批只作晋级信号，不宣称区域最终达标。
8. 小批通过后，`full-closed-loop`：同原300开发任务seed0、每回合最多600步的真实滚动学生闭环，继而传感器/网络选头/原生参考/实际物理及指标重放。在线只加载一份学生模型。完整结束不自动代表达标。

## 耗时、资源与估算依据

- 两拟合父任务实测14.59秒；39任务线性约4.7分钟，困难任务及独立审核预计5～25分钟。
- 冻结隐藏态生成、停止拟合与开发检查预计1～5分钟，单批反向已验证；正式合格父任务数未知。
- 若停止修复通过，重新112父任务银行预计20～45分钟，参考上次实际1710.84秒；固定评分约数秒，加完整性检查预计1～3分钟。质量未过时跳过该重标注阶段，使用预先固定原模型组合。
- 独立21父任务预计5～15分钟；21完整泊车及审核约3～10分钟；300完整闭环及审核约30～90分钟，失败超时率影响较大。
- **总估计1～3小时**，不是保证；门槛失败可能提前结束。银行阶段活动预算7200秒，拟合1800秒，闭环/其审核各10800秒，不自动扩。CPU为主，内存估计1～4GB、额外磁盘0.5～1.5GB。保持同环境、无GPU要求。

## 进度、停止、异常与恢复

- 数据/评测有BEGIN/END、progress.json及逐任务units/completed.json；评分/停止拟合打印epoch并输出报告。正常银行report completed与independent-review verified、开发/独立质量门槛分别判断。
- Ctrl+C或当前活动阶段目录STOP可中止有界运行，保留完成单元；确认原进程退出后，用户主动STOP须移除该阶段STOP再恢复。完整银行恢复保持报告SHA，不自动重做完成任务。
- **源码/参数/输入SHA完全一致且异常原因已核清**时：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_neural_three_steps.ps1 -Resume
```

- Resume按身份跳过完成数据/执行及检查点，不扩预算。`stop-fit`和`score-refit`是短时整段拟合，不支持半段优化器恢复；若只留下plan无完整report，脚本会拒绝覆盖，应反馈Agent诊断，再为该阶段指定新输出和恢复步骤，不删除旧产物强行继续。
- 独立质量失败不更换模型复试同一21父任务；小批失败不继续300；不以放宽阈值、增加epoch或重新选seed绕过。改源码/配方或需新长时间重跑时另立具体计划及相应授权。
- 遗留run.lock先核所属PID确已退出，不在原进程运行时删锁或启动重复任务。用户运行期间Agent不重复作业/自动重试。

## 禁止覆盖、反馈与验收

原283/300组合、旧两银行/8+6轮训练、四组评分研究、失败分解和所有预检只读保留。新根首次存在即拒绝，模型保存拒绝覆盖；默认网络注册表不替换。

反馈输出根、退出状态、console日志、pipeline-plan、selected-model、各银行plan/report/independent-review、各拟合plan/report/candidate，以及独立acceptance与小批/300执行/审核。保留全部units；异常反馈最后阶段和完整错误。

Agent先核任务/代码/配置SHA、39/112/21/300实际分母、检查点与完成状态，再分析指标。正式300需全局到达>70%、碰撞<10%；S4/S8各自相同门槛单列，全部通过才all_targets_met。同时比较旧成功逐例得失、末位姿、完整车体余量、路径长度、泊车时间、跟踪误差及感知/网络/MPC时延。300仍是开发集，不替代论文多seed和未调参独立测试。
