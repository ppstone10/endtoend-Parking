# LT-20261124 · 共享候选滚动执行与同次编码缓存扩展银行

状态：**完整完成；用户明确授权Agent代跑，40父任务、795单元及795完整重放通过，近端训练覆盖门槛通过。任务T-180332；未训练或采用新模型。**

结果见[正式验收报告](../reviews/2026-11-24-shared-selection-expanded-bank.md)及输出根目录`completion.json`、`acceptance-review.json`。本次已完成，无需再次执行collect。

## 目的和主要变量

当前8个训练父任务仅4个拟合父任务，56条拟合候选里下一周期接触正例只有1条；外部风险末层/全MLP、近端目标和置信门槛对照均未保持留出效果。下一步先建设更充分且可审计的数据，而不是继续调同一小组或改默认模型。

主要变量为训练侧实际滚动数据覆盖：固定S4/S8各16拟合+4内部留出，共40父任务；另各2个新留出只预留不采标签。所有候选生成权重、MPC、感知和原B续行策略冻结。保留原首轮/中间/倒数第三轮，增加最后一轮查询，可在同一父任务银行中做末查询增量消融。本任务属于数据建设，不声称单独识别“规模”与“末查询”的因果收益。

本计划不训练模型、不运行学生300回合、不改A/B采用状态；后续必须先审核标签覆盖，再决定评分器或轨迹训练。没有A*、专家补救或几何修点，所有参考为共享NN的原生输出或上一条已发出的NN参考。

本次仍为原静态B策略的数据建设，T5事件载荷不会被注入，不是A动态场景训练。A动态场景有效性和后续动态数据另行处理；不能用本次银行宣称动态避障达标。

## 冻结输入与身份

- 工作目录：`D:\program\endtoend Parking`。
- 环境：`D:\conda\envs\endtoend-parking\python.exe`，Python3.12.13、Torch2.13.0+cpu，CPU单线程。不得改用C:\Python314或在运行中升级依赖。
- 已准备目录：`runs/verification/shared-selection-expanded-20261124`。
- plan.json SHA256：`20fd250e85e2dc9372ecab2132b7b9c157769809d5a7d548a17a5ccd6762994d`。该计划已固定全部40+4父任务、分组、排除名单及代码/模型/数据SHA；不得编辑旧plan。
- 共享模型：`runs/verification/shared-score-factorial-20261123/prefix-rank/candidate.pt`，SHA256 `a90607f855f8c89aedf634f63378b9f18c2b12632ec274e07b4ac6acc6f15017`；只用其原生四头轨迹，内部旧评分不用于选轨。原坐标模型指纹也在来源计划中绑定。
- 原风险头：`runs/verification/portfolio-risk-fit-20261118/ranker.pt`，SHA256 `d204c0ccbbe1465614e38b91dd1638b3ca7eecdca0adbc45bcbdefbc9b44c1bf`。
- 训练输入：`runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz`，仅加载task_meta和初态，不读专家轨迹。旧val文件只做谱系SHA核验，不载入样本作拟合或本次采集；S9不读取。
- 排除本轮已消费或预留的16个留出父任务，排除旧正式开发/新布局父任务；原parent_partition保持。全部名单在plan及excluded-parent-ids.json中。
- 固定dt=.1、原MPC horizon10/replan_every10/max_steps600、trigger=.65/gap=.35、上一参考语义不变。到达标签仍为原位置+航向到位，**不含2秒停稳**；用于规划/选择研究，不冒充完整停车验收。

## 已完成预检

- readiness.json为ready_for_user_formal_run，preflight_verified=true，formal_started=false。
  readiness记录交付时预检状态；正式是否启动/结束还须联合日志、PID、formal-activity及completion核验，不能仅凭此交付标记判断。
- 首父任务1605的基线+首轮四头共5个测量单元及5次完整重放通过；基线状态/控制/选择与旧已审计记录逐值一致。
- 同次共享context、完整原生四头/stop、实际BEV缓存逐值核验通过；没有额外共享前向。
- 短预检约45.65秒，已计入当前T-152102累计账本；正式任务复用这5个完成单元及其审计，不重跑。
- 代码/接口：experiments/shared_selection_expanded.py、shared_selection_cache.py及scripts/run_shared_selection_expanded.ps1均存在；短预检实际执行成功。执行期Spec独立SHA/snapshot绑定，收尾状态文案不改变运行时身份。

## 顺序命令

以下为本次实际执行命令，供记录；任务已完成，无需重跑。**不要再执行prepare或重跑preflight**：

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
& $parkingPython -X utf8 -c "import sys, torch; assert sys.version_info[:2] == (3, 12); assert torch.__version__ == '2.13.0+cpu'; print(sys.version, torch.__version__)"
if ($LASTEXITCODE -ne 0) { throw '环境版本变化，请先由 Agent 核对' }
& .\scripts\run_shared_selection_expanded.ps1 -Mode collect *>&1 |
    Tee-Object -FilePath 'runs/verification/shared-selection-expanded-20261124/formal.log' -Append
```

用户已针对本计划明确回复“你来给我执行”，Agent按上述collect命令代跑；本次授权只含采集与审计。

## 估计时间与资源

- 预计2～4小时，正式累计活动预算14400秒，包含已完成短预检的约45.65秒。
- 依据：本轮120测量+120重放约千秒量级；缓存预检10次真实执行约40秒。正式40父任务，每个最多4查询、每查询4～5候选，加40基线，上限840测量单元及840完整重放；短查询去重或无上一参考时实际分母较小。
- 全部父任务固定，不按结果减少样本；不同任务可能600步超时且预演更多，实际耗时不确定。4小时预算耗尽即停，不能换目录重置或自动扩预算。
- CPU：1线程Torch/BLAS；GPU不使用；RAM约1～3GB；新增磁盘预计1～4GB，建议至少5GB可用空间。当前代码会加载旧模型作配置兼容，但B轨迹前向只调用共享模型，没有教师在线接管。
- 本任务没有正式效率比较；其他实验可独立进行，但应避免抢占导致预算估计失效。正式A/B效率仍需另开独占窗口。

## 输出与正常进度

- 根plan.json、readiness.json及source-snapshot：固定身份。
- B/units/parent-*/completed.json与attempt-*/payload.pt：状态/控制、原生候选、单次输入/编码缓存与SHA。
- B/progress.json：完成父任务、查询、单元数；父任务应逐步达到40。单个父任务内持续出现BEGIN/END，长时卡住需检查日志，不仅看计数。
- B/audit-progress.json、B/audit/units、B/independent-review.json：独立转移/几何和完整重放。
- B/bank.json：shared-selection-rolling-bank-v2索引；每组input_cache_unit指向完成payload。保留近端接触、完整后缀到达/碰撞/余量、完整参考资格，绝不把完整参考不合格改标为正轨迹。
- B/execution.json、formal-activity.json：累计活动时间；formal.log为完整终端日志。
- 成功标志：completion.json.status=audited，parent_count=40，拟合32/留出8，无重复父任务；reserved独立4父任务不在本次bank中。单元分母由实际去重查询和候选数决定，必须等于审核分母，不能强写840。

## 停止、异常、恢复

- 需要正常停止时可在根输出目录创建STOP文件；下一次预算检查会停止并保留完整单元。不要强杀窗口或删除输出目录。
- 正常Python异常会保存attempt/error和累计用时。反馈日志后由Agent先检查身份、退出/锁状态与已完成单元，再决定恢复；不得擅自重跑或直接删锁。
- 若源码/模型/输入SHA不变，Agent核验后移除STOP（如有）并再次执行原collect命令；只复用SHA验证通过的完整单元和审计，未完成attempt不会冒充完成。
- 若必须修代码，原计划不可原地改SHA恢复；建立新版本计划，并明确证明哪些旧单元可复用。
- 若强制结束导致遗留run.lock或存在未记活动时间，先反馈PID、终止时间和日志，由Agent补核后处理，不自动清锁、归零或扩预算。
- 预算耗尽也必须先复核并另行计划；不通过重置B/execution.json、改旧plan、换目录或后台续跑绕过。

## 禁止覆盖

保留本目录已有5个预检单元；全部neural-dynamic-calibration*、neural-exploration-extensions*、neural-dynamic-candidates*、neural-dynamic-retention*、shared-selection-confidence*以及旧训练/测评目录只读。不导出accepted.pt，不替换默认模型，不git commit/push。

## 完成后反馈与Agent验收

请反馈输出目录和completion.json、formal.log尾部、B/bank.json、B/independent-review.json、formal-activity.json；这些文件原地保留即可，无需手动搬运大payload。

Agent先核验plan/代码/模型/输入、完成状态、40父任务32/8分组及4个预留隔离、单元/审计分母、缓存/候选/控制SHA，再分析：

1. 下一10步接触正/负例的独立父任务覆盖，拟合至少8个、留出至少4个有近端接触信息，不能以单例大量复制充数；不足则不得直接开始近端评分训练。
2. 当前所选失败而至少一个原生候选滚动成功的恢复机会，按父任务而非重复帧计数，拟合/留出分别报告；完整参考资格与滚动到达分开。
3. 第一/中间/倒数第三/最后查询的标签差异、各头/上一参考/场景差异、近端与完整后缀的矛盾及实际控制误差。
4. 原始BEV/共享context/原生完整点/stop缓存是否足以支持后续评分器比较；不以采集完成直接宣布学习方向有效。

核验后才设计一次受控训练及正常闭环/新留出验证；若该阶段又预计小时级，另行交付具体计划。本次不自动串行启动。
