# LT-20261125-robust-future-labels

**状态：已按本次明确授权完整执行，exit0；质量未晋级，不重复启动。** 32父任务/64查询、570新增测量及570完整重放、4已审计复用引用全部完成，8个折模型均训练200更新。原协议128分支查询：原B92/36、hard87/41、soft90/38；soft无恢复、新增2碰撞，因此最终soft模型和条件12正常闭环未启动。阶段活动7168.46秒（含预检），低于21600秒上限；承接此前活动后总上界27374.76秒。产物核验见根目录`final-review.json`及[研究记录](../reviews/2026-11-25-candidate-score-exploration.md)。以下命令/预检估算保留为档案。

## 目的与唯一主要变量
比较相同32fit父任务、相同64个首轮/中间查询、相同9914参数评分网络的hard seed0标签与三种配对未来续行的经验soft标签。模型/输入/训练预算/推理门槛不变，只改变监督分布（及按相同公式计算的训练侧类别权重）。不训练或改动轨迹/stop/共享编码器，在线MPC不做未来扰动，无A*。

两个已审计诊断案例只支持“硬标签存在未来控制不确定性”的假设，未证明它解释全部CV失败；gain/tie和harm/tie变化未出现优劣方向反转。该流程是待检验机制，不保证收益。

## 冻结输入、版本和参数
- 工作目录：`D:\program\endtoend Parking`；唯一环境：`D:\conda\envs\endtoend-parking\python.exe`，Python3.12/Torch2.13.0+cpu。
- 原银行：`runs/verification/shared-selection-expanded-20261124`，SHA `42246915c9ec921f271d208e9a4da7547fe89ae627df39f605b5b9e6befc7aa3`；只使用32fit，每父任务固定四查询中前两个。验证仍使用这些父任务完整四查询，四折24训练/8验证。
- 原生轨迹模型：`runs/verification/shared-score-factorial-20261123/prefix-rank/candidate.pt`，SHA `a90607f855f8c89aedf634f63378b9f18c2b12632ec274e07b4ac6acc6f15017`。外部原风险模型/全部原依赖在输出plan的hashes中冻结；不覆盖旧模型。
- 当前计划574个新未来引用，其中4个复用已审计探针；实际新测量570、新完整重放570。seed0已有287个候选单元只读复用，另两future seed按`future-mpc-v1|parent_id|query_step|replica`的SHA前8位产生，候选之间配对。只在查询后至少10控制步的下一规划前重置该控制器随机流一次。
- 神经网络/优化：原62×32序列与146维scalar，200更新、Adam .003、锚定.01、seed20261125；三类目标harm/tie/gain，概率行和1；hard/soft均使用明确none归约和同父任务权重、训练侧逆类别修正，gain≥.55/harm≤.15。
- 正常确认只允许soft候选，固定沿用尚未执行的12个配置（S4/S8各6）；不读取已消费的16评分留出重新挑模型。新12使用原在线MPC协议，不注入future seed。
- 精确任务、源码、快照、已复用单元和检查点身份：输出`plan.json`与`cases.json`。正式前应检查plan SHA与readiness一致。
- plan SHA：`14ed2eab514b630ef095f99c968caeaa41477d82b9543fc79afe1808c54f2e8b`；预检报告SHA：`864bf2ad976727f627a5de1368eaca0705555be0de64302fcf7e881e32f60a1a`。18测量/18完整重放已通过；真实hard/soft各10更新smoke通过，累计预检374.57秒、当前全活动上界20580.07秒。570新单元中18已完成，正式补齐552测量/552重放，另4引用复用。

## 执行顺序与可复制命令
入口、5项定向单测、编译、18/18真实预检及未授权入口拒绝检查均通过。以下正式命令可由用户自行执行；Agent仅在收到本次明确授权后代跑。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
# Agent将先完成；既有目录不要重复prepare/preflight。
& .\scripts\run_robust_candidate_labels.ps1 -Mode inspect

# 仅预检通过后，由用户自行执行，或针对本次明确授权Agent代跑。
& .\scripts\run_robust_candidate_labels.ps1 -Mode run -Authorized *>&1 |
    Tee-Object -FilePath 'runs/verification/robust-candidate-labels-20261125/formal.log' -Append
```

run内部顺序固定：复用预检/探针→补齐所有未来单元→全部独立审计→audited银行→hard/soft四折→唯一soft门禁→通过才全32fit训练→通过才12正常旧/新执行及重放。未通过门槛的条件阶段不启动，流程完整结束不代表模型通过。

## 耗时、资源与累计预算
预计新增阶段约2.5～4小时，主估计9021.06秒（2.51小时，含已完成预检）；根据真实预检每步成本75分位、原287单元实际步数、两新未来及重放×4和1.25不确定系数，并加600秒训练/记录余量。硬上限21600秒（6小时），包含准备/预检/复用活动，不在正式启动时归零；全600步保守估计26129.60秒（7.26小时）高于本次上限，存在超时中断风险，不保证最坏场景完成。正式剩余预算约21225秒，预检不重跑。

之前活动上界约20206秒（含保守余量）继续记录；本次需新授权的总体上界约41806秒。上次80新任务授权不自动扩展到本次多未来采集。短预检上限900秒，并处于前一轮追加2400秒剩余预算内；当前追加上界882.69秒，未扩大此前短探索预算。

单个worker、调度全局互斥，Torch1线程/CPU，无GPU；NumPy按既有环境运行，不提供全系统独占保证。本轮计时只用于进度和预算，不能宣称部署提速。预计内存1～3GB、额外输出约1～5GB，具体依实际步数/缓存大小而变。

## 输出、日志与检查点
根：`runs/verification/robust-candidate-labels-20261125`。
- `plan.json`/`cases.json`/`contract-snapshot.md`/`source-snapshot`：冻结输入与完整清单。
- `preparation`/`preflight`/`bank-preflight.json`：短预检与smoke，模型`smoke-only.pt`不能当候选。
- `B/units`/`B/progress.json`/`B/audit-progress.json`：原子单元和重放进度；`bank.json`只在全量审计后出现。
- `learning/fold-*-review.json`及8个fold checkpoint：hard/soft同折；`selection.json`是唯一选择依据。
- 只有通过门槛才有`learning/candidate.pt`和`fresh-normal`；`pipeline-report.json`为流程终结，`execution.json`为新增阶段活动。
- `formal.log`、`error.json`、`formal-start.json`：正常/异常及防重复标记。

## 正常进度与成功标志
正式开始后readiness.running、进度中的completed_queries逐渐至64，new单位总数570（含已预检部分），4复用单元另有原审核证明。全量银行status=audited、32父任务/64查询/574引用；再完成4折、模型输入/权重与银行SHA一致。

任务执行成功：exit0、pipeline-report.status=completed、数据和所有实际触发阶段审计完整。质量成功：soft原协议128查询对B净增≥4成功、恢复≥2父任务、无新增碰撞、两场景不退化，且比hard控制至少多2成功；正常12至少11到达/0碰撞、净恢复≥3父任务。仍不授予全场景达标、部署或原生整段安全资格。

## 停止、异常、恢复及禁止覆盖
可Ctrl+C或在根创建`STOP`文件，工作进程在预算检查处停止。保留`error.json`、完成清单和失败attempt；不得删除formal-start/锁来自动重试，也不覆盖任何旧根、NN权重或验证数据。

异常或预算不足：用户反馈文件位置→Agent先核验身份、日志尾部、退出状态、真实分母、检查点和单元摘要→另写恢复计划。再次小时级运行仍须用户执行或针对本次明确授权，不自动串行新阶段。

## 完成后反馈与Agent验收
反馈根目录及`pipeline-report.json`、`execution.json`、`formal.log`、`bank.json`、`learning/selection.json`，若有则同时反馈`error.json`、`fresh-normal/report.json`。

Agent核对计划/源码/模型/银行SHA、32fit与12holdout分离、所有574引用的测量/审计（含4复用）完整、三未来配对与当前输入/前缀相等、hard/soft同输入同预算、原协议CV及分场景、正常配对净得失和碰撞。只报告实际执行分母，保留负结果，未经新用户指令不提交Git、不采用模型。
