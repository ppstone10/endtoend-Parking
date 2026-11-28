# LT-20261125 · 新任务覆盖增量与固定神经偏好评分完整流程

状态：**完整执行结束、质量未晋级；不得重复启动。** 80新父任务、1594测量/1594完整重放、7个规模/折模型及16新评分留出已完成，exit0、活动19692.69秒。开发CV原B244/140，固定raw评分238/146；唯一96模型的新16评分留出35/29，也弱于原B36/28，因此条件120正常闭环和4预留未启动。详见[研究记录](../reviews/2026-11-25-candidate-score-exploration.md)。以下预检信息和命令保留为运行档案，不是新的启动指令。

预检证据：零偏好运行时1测量/1完整重放与原B状态/控制/选择一致；两片各5测量/5完整重放及同次BEV/context/原生四头/stop缓存通过，合计11/11。所有976绑定及96父任务拟合折划分检查通过；每折仅原32fit子集就已含harm/tie/gain三类，未用新留出检查标签。readiness=ready_for_user_formal_run、formal_started=false，无全局任务锁；当前可用磁盘约165.8GiB。

本轮短探索与本次预检累计224.39/2400秒（含前一阶段83.73秒），正式将继承该活动；新两片已完成的10个采集测量与10次审计复用。学习/120闭环/4预留属于尚未触发的条件分支，没有声称实测通过。

## 目的与唯一主要变量

检验新增独立物理任务覆盖能否让固定神经评分器获得跨任务收益。原32拟合父任务保持，增加64fit与16holdout，比较32/64/96训练集合；模型族、损失和门槛固定，主要变量为新增任务覆盖，不将旧/新分布变化简单称为纯样本数因果。

模型固定为候选轨迹+实际BEV条件的harm/tie/gain偏好头，先保留原B选择，只有gain≥.55且harm≤.15才替换。原共享编码器/四轨迹/stop和MPC完全固定，评分头200更新、Adam .003、seed20261125、原权重锚定.01。没有A*、专家轨迹、几何修点、S9或CARLA。

当前5种短探索均未通过无新增碰撞门槛，不宣称新方法已有收益。本计划是一次有明确停止条件的数据覆盖实验，不自动采用新模型或启动300回合。

## 固定输入、数据身份与范围

- 工作目录：`D:\program\endtoend Parking`。
- Python：`D:\conda\envs\endtoend-parking\python.exe`，Python3.12.13、Torch2.13.0+cpu。Torch/BLAS单线程，GPU不使用，不升级依赖。
- 根输出：`runs/verification/candidate-score-growth-20261125`。
- root plan SHA256：`ea85effb32cba3706bad692c621b198f6388d1d4eaba484847bba3ecabd9ee96`；976项源代码、数据/模型及已完成清单绑定。三份执行期Spec分别入SHA并归档snapshot。
- 片1 plan SHA：`3e1c24fb0fbb0c37f07536a4274c9f4f4f2afd9314e86c0d32ddcb911d8eb4d7`；片2：`c3d3d614bf8808224686f479f7a3e8ebfa4d654818fcf4fcfe6d48f37af1427c`。
- 原银行：`runs/verification/shared-selection-expanded-20261124`，795测量及795完整重放已审核；bank SHA `42246915c9ec921f271d208e9a4da7547fe89ae627df39f605b5b9e6befc7aa3`。只复用其中32fit用于训练，旧8留出不用于重新选模型。
- 共享轨迹模型：`runs/verification/shared-score-factorial-20261123/prefix-rank/candidate.pt`，SHA `a90607f855f8c89aedf634f63378b9f18c2b12632ec274e07b4ac6acc6f15017`。原风险头：`runs/verification/portfolio-risk-fit-20261118/ranker.pt`，SHA `d204c0ccbbe1465614e38b91dd1638b3ca7eecdca0adbc45bcbdefbc9b44c1bf`。
- 新80任务：S4/S8各32fit+8holdout，原parent_partition哈希划分不改；root seed2026112501、任务index≥700000。两片各40（32fit/8holdout）。元数据/初态/目标/模板和分片已在plan固定，绝不按NN结果换任务。
- TaskSampler沿用项目已实际使用的新任务生成方式，目标为题目给定候选中离初态最近者，不搜索路径。80物理指纹互异，且不与原40+4预留重复。原正式任务ID排除。
- S8固定场站地图：本次主要新增起点/任务实例，不是新增导向墙/称重台几何。已记录静态环境指纹：S8一类环境、S4六类环境。不得以换seed宣称新地图泛化；未搜索证明所有新任务可达。
- dt=.1，MPC horizon10/replan10/max_steps600，原B trigger=.65/gap=.35及上一参考冷却不变；NN原生dt=.2、首停语义不变。T5载荷不注入，到达不含2秒停稳，本任务仅静态规划/选择研究。

## 顺序和门禁

1. 复用预检单元，对两片完成原B基线、首轮/中间/倒数第三/末查询及每原生头/可用上一参考的一次干预。每单元逐状态/控制/几何核验及完整NN重放，通过后才产生银行v2。
2. 原32fit、原32+片1fit、原32+两片fit构成32/64/96三固定训练集合。96fit固定分层4折，每折72训练/24验证。全程只看fit的标准化、类别权重和开发结果，训练轨迹权重零更新。
3. CV必须无新增碰撞、两场景不退化、至少4个恢复父任务、净增8个成功查询才具备晋级资格。三个规模最终checkpoint全部冻结并保存selection后，才一次报告16新评分留出的学习曲线；唯一可晋级者预定为96，不改选64/32或调参。
4. 96具备CV资格且16新留出至少1恢复父任务、无新增碰撞、两场景不退化时，运行120已知任务正常闭环（原40+新80）及120完整重放，原B基线从已审核银行复用。
5. 正常闭环整体至少4净恢复、零新增碰撞、两场景不退化；16新留出正常闭环还须至少1净恢复且零新增碰撞。满足后才运行4原独立预留的旧/新配对8单元和8完整重放。
6. 任一门槛失败则停止晋级并完成结果报告，不替换A、不自动测300回合。离线/CV/小样本改善都不能替代原独立总体联合目标。

## 预计耗时与资源

- 正式流程预计4～8小时，累计硬上限32400秒（9小时）。两个采集子阶段各14400秒上限；外层时间覆盖所有阶段，不重复求和同一段时间。任何一项超限即停，不自动扩预算。
- 依据：原40父任务795测量+795完整重放累计9152.99秒。新80理论上限1680测量+1680重放；样本回合长度/查询去重/上一参考资格不同，实际分母不能预填1680。新任务短预检用于校核成本，不作为正式效率比较。
- 训练是约万参数的小评分头，输入缓存已在采集阶段产生，预计数分钟；120新闭环及120重放约20～60分钟，不确定性取决于600步超时比例和CPU负载。4独立配对及审计约数分钟，均为条件阶段。
- 短探索及短预检统一在2400秒内，正式明确授权后继承既有活动纳入32400秒，而不是清零。预检缓存也算入两片已完成单元并复用。
- CPU单线程，RAM约1～3GB；磁盘预计新增3～8GB，建议至少12GB可用。仅一个采集/训练/审计worker顺序执行，避免争抢；本任务不作A/B正式时延结论。

## 可复制命令

以下入口已可运行；不要重复prepare/preflight，不要另起并行采集。

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
& $parkingPython -X utf8 -c "import sys,torch; assert sys.version_info[:2]==(3,12); assert torch.__version__=='2.13.0+cpu'; print(sys.version,torch.__version__)"
if ($LASTEXITCODE -ne 0) { throw '环境变化，停止并核对' }
& .\scripts\run_candidate_score_growth.ps1 -Mode run *>&1 |
    Tee-Object -FilePath 'runs/verification/candidate-score-growth-20261125/formal.log' -Append
```

Agent只有在用户针对本次完整流程明确授权后才代跑该命令；“继续/持续探索”不自动授权小时级作业。代码默认Mode=prepare，不能把默认调用当启动正式。

## 输出、正常进度与成功标志

- root plan/readiness/source-snapshot/generation-inventory：固定身份和分工。preparation/activity/execution、runtime零更新及其审计为短预检证据。
- shard-1、shard-2：B/progress逐父任务/查询推进；B/units/completed.json及payload；B/audit-progress、audit/units、independent-review；bank/completion/execution分别是该片完成，不代表整流水线完成。
- formal-start.json是原子启动标记，禁止重复run。readiness运行时更新running。formal.log记录BEGIN/END/SKIP VERIFIED；每片完成40、32/8父任务，无重复、测量与审计分母一致才算片成功。
- learning/inputs、parent-folds、4个CV checkpoint、3规模checkpoint、selection、holdout-review、report。新16留出是一次预定学习曲线检查，不是可反复调参的数据池。
- closure与independent目录只按门禁创建；没有创建时从learning/report读取停止原因，不当成运行失败或冒称通过。
- pipeline-report.json.status=completed表示整个预定流程按门禁结束，可为quality_rejected；candidate_adopted=false、trajectory_weights_updated=false、S9_read=false。不以completed直接宣布方法达标。

## 停止、异常、恢复与禁止覆盖

- 在根目录创建STOP即可在下一次预算检查正常停止；采集时外层STOP与子阶段STOP都被检查。保留当前完整单元、error/execution/日志；不要强杀或删除目录。
- 正式入口用原子formal-start防重复；当前版本不提供自动恢复/重试。异常后不要直接再次run或删除formal-start/run.lock；反馈PID（如仍存在）、退出/日志尾部、全部execution和完成目录，Agent先核验身份与未记时间，再准备针对性恢复版本及命令。需要再次小时级运行时仍需针对该次授权。
- 强杀遗留锁必须核对所有者PID确已退出，禁止盲清。代码/模型SHA变化必须新版本方案，不能修改旧plan使其“恢复”。
- 原始共享银行、所有历史score/candidate探索目录及本根已完成产物均保留；不导出accepted.pt，不覆盖默认模型，不git commit/push。三规模比较、门禁与父任务名单不可在看到结果后调整。

## 完成后反馈与Agent验收

反馈根目录、pipeline-report.json、formal.log尾部、execution.json及learning/selection/holdout-review/report；若异常则反馈error和两片进度。大payload原地保留即可。

Agent核验根/两片计划、代码/模型/数据/Spec快照、退出/锁、80新物理任务、64/16分组、96fit及4折隔离、三checkpoint先于留出、所有单元/审计分母和账本继承；再分析32/64/96学习曲线、分场景收益/新增碰撞、正常闭环与最终4配对的真实范围。未经独立完整测评不得宣称总体>70%到达/<10%碰撞或重大最终突破。
