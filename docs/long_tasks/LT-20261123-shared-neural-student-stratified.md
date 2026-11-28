# LT-20261123：共享学生分层选样修正版正式流程

状态：**部分完成，按预设评分联合门槛停止**。用户明确授权的修正版已完成teacher/student各112父任务、各224查询的采集与独立审核，坐标训练8轮通过，评分训练6轮全部未过内部联合门槛，进程退出1；正式300回合学生测评未启动。不得以Resume绕过质量门槛或宣称学生达标。详见[实际结果](../reviews/2026-11-23-shared-neural-student-training.md)及输出根acceptance-review.json。执行/修复任务T-092433，契约NN-SHARED-004/005。

## 原因和修正边界

原直接在每场景排名取16，再划分父任务，S8仅1留出且S2/S5/S6无留出；即使候选全成功也过不了困难区至少2父任务资格。现先固定父任务归属，再按场景分层抽样，7场景均13拟合/3留出；总112、模型、标签/MPC、预算及门槛不变，不根据结果筛任务。修改前2项回归失败，修改后14训练数据测试通过。PS PrecheckOnly新增panel数量/索引预检，schema v2保存完整抽样清单；当前全112元数据验证通过，安全正标签覆盖仍须正式采集后检查。

## 目的与主要变量

将实测选定的position/reflection/continued/no_position四候选压缩为共享编码器、四轨迹/停止头和内部评分头，替代独立编码器及外部选轨。固定传感器、输入语义、原MPC、容差与判分；结构、停止监督和学习选头共同变化，属于整体学生方法验证，不能归因于单一结构。

在线只有传感器→共享神经网络→原样选头→原MPC，无A*、教师接管、解析修补或私有MPC选轨。离线教师可截取原神经输出已生成的安全目标前缀，不生成/移动点；学生评分银行及在线输出禁止此裁剪。

## 输入、代码身份与固定参数

- 工作目录D:\program\endtoend Parking；唯一Python D:\conda\envs\endtoend-parking\python.exe，环境endtoend-parking，PyTorch CPU单线程。
- 消融根runs/verification/shared-neural-ablation-20261122，六组各300已审核；pruning-review选drop-position_short，283到达/17碰撞。四头顺序如上；三份独立轨迹权重，reflection复用position。
- 原权重/输入/控制身份由正式消融plan绑定SHA；运行时pipeline-plan.json及分阶段plan保存新代码/输入/模型SHA。当前入口身份清单见runs/verification/shared-neural-student-pipeline-20261122/stratified-pipeline-precheck.log。存在未提交研究文件，git HEAD不代表完整版本。
- 原始训练父任务来自runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz及manifest，跳过recovery，仅读取元数据/起态；BEV现场重建，不读取旧专家轨迹，不回灌300开发任务。
- 输入5通道image/semantic/per_view_v2；goal(x,y,yaw)、state(v,omega)，320点、dt0.2，v2 sine_2d/hidden128/base32/attention4。原NominalPreviewMPC dt0.1/H10，每10步重规划，单回合最多600步。
- 每场景16、7场景共112父任务；每任务最多起步/中途2查询、每银行最多896候选。先固定哈希父任务分组，再按场景×分组独立排名抽样，每场景13拟合/3留出，同父任务帧不跨组。teacher银行v2使用goal_prefix离线停止标签，student始终native原生首停。
- 坐标正标签须整条参考0.2m车体净空、末点联合达标，原MPC保持执行到达/无接触/零0.2m违规。每头至少8拟合/2留出合格父任务；S4/S8各组至少2个合格父任务。评分还需每头到达/碰撞正负父任务覆盖；不足即停，不用重复帧补数。
- 坐标Adam lr1e-4、8epochs、batch4、seed20261122，teacher forcing 1递减至0，轨迹/累计停止及末段/末点监督。评分Adam lr1e-3、6epochs、batch4；冻结共享/轨迹，使用同次学生前向的审核缓存，轨迹指纹必须不变。
- 新输出根runs/verification/shared-neural-student-stratified-20261123；各银行、拟合、正式执行活动预算分别10800秒，不自动扩预算，不替换默认模型。

## 已完成的预检

本修正版最终证据：112父任务元数据7场景均13拟合/3留出；PowerShell PrecheckOnly退出0并保存索引/源码SHA；新版本真实两任务银行采集及独立audit通过，4查询16候选10合格；真实单批反向+Adam更新0.581秒通过、无导出checkpoint；最新学生入口20转移/2查询独立重放verified、formal=false。产物分别在runs/verification/shared-neural-stratified-bank-preflight-final-20261123和shared-neural-student-stratified-entry-preflight-20261123。源码修改前两项回归失败，修正后14训练数据测试通过，compileall及diff空白检查通过。

native同2训练父任务、4查询16候选实际保持执行全到达，但原生末点全部不合格，正标签0，真实训练冒烟按设计拒绝；旧负证据及v1源码快照保留。

v2 goal_prefix相同2任务，13/16缩短，10/16通过全部严格资格；原NN输出、标签规则及执行物理几何独立审核verified。S8起步仅continued/no_position合格，不能保证全112覆盖。真实单样本反向+Adam更新0.525秒、有限损失、轨迹参数更新；无导出模型，非正式训练。

最新学生入口2任务各10步、20实际转移、2次传感器/选头重放verified，teacher_networks_loaded=0、formal=false。PowerShell -PrecheckOnly实际退出0，不启动正式任务。定向测试覆盖父任务隔离、阶段冻结、禁止学生裁剪、独立GRU等价及epoch恢复。

## 依赖顺序与可复制PowerShell命令

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
# 只检查身份与入口，不启动正式任务
.\scripts\run_shared_planner_student.ps1 -OutputRoot runs/verification/shared-neural-student-stratified-20261123 -PrecheckOnly
# 正式运行：由用户执行，或另获针对本计划的明确Agent代跑授权
.\scripts\run_shared_planner_student.ps1 -OutputRoot runs/verification/shared-neural-student-stratified-20261123
```

脚本串行执行：

1. 复核最终消融与全部审核，保存pipeline-plan.json和console日志。
2. teacher-bank：112训练父任务现场采集→逐候选原MPC保持执行→独立audit→覆盖check。
3. coordinates：8epochs坐标/停止训练→内部自由解码筛选→candidate.pt。loss改善、原生目标支撑不退化、S4/S8须有支撑，无合格epoch即停。
4. student-bank：仅加载坐标学生，在其实际访问状态采集原生候选和同次前向缓存→实际保持执行→audit→覆盖/指纹check。
5. score：只训练评分6epochs→内部BCE改善、所选到达不降/碰撞不增→candidate.pt，轨迹指纹不变。
6. student-preflight：2任务×10步及独立audit。
7. student-evaluation：相同300开发任务seed0、每回合最多600步的独立学生闭环，继而逐任务物理/传感器/网络/实际参考及执行指标重放audit。

所有前置均由脚本检查；未来candidate.pt是上一命令实际输出，失败时不启动下一阶段。不能手工跳过质量门槛。

## 耗时与资源

teacher采集实测2父任务19.30秒，线性112约18分钟，含困难任务与复核预计20～45分钟。单样本更新0.525秒，batch4/8epochs含验证预计5～25分钟，合格比例与批处理尺度未知。学生银行估计20～60分钟，参考NN约159ms/查询和600步上限；训练学生尚不存在，访问及超时率不确定。评分缓存训练预计1～10分钟；300闭环与独立audit预计30～90分钟。

全流程保守预计**1.5～4小时**，门槛失败可能提前停止，不是完成时间保证。CPU为主，无GPU要求；内存暂估1～4GB、额外磁盘0.1～1GB，以实际为准。阶段活动预算不同于总墙钟估计。

## 进度、异常、停止与恢复

- 银行/执行逐任务提交units/task-N/completed.json，训练逐epoch保存模型/优化器；BEGIN/END、progress.json显示分母。报告status=completed，银行/评测另需independent-review verified，两训练internal_gate_passed须true。
- 不并行运行会刷新相同pruning-review的PrecheckOnly、prune或teacher collect入口；预检完成后再正式采集。若输入被改写，保持原身份保护拒绝提交，先诊断而不绕过校验。
- Ctrl+C或在当前阶段目录建立STOP可停止。确认原进程退出，保留完整单元；未完成epoch从上一完整epoch重跑。用户主动STOP需确认退出后移除该阶段STOP才恢复。
- 参数/代码/数据/模型SHA不变且异常原因已核清时：
```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
.\scripts\run_shared_planner_student.ps1 -OutputRoot runs/verification/shared-neural-student-stratified-20261123 -Resume
```
- 代码漂移、覆盖不足、无合格epoch、缓存指纹不同、超预算均先反馈诊断，不编辑plan、弱化资格或自动扩预算。质量失败不能靠Resume强行进入后续。代码/参数需改变时新输出根、另立计划。
- 强杀遗留run.lock先确认所属PID退出并反馈Agent核对，不直接启动第二作业。用户执行期间Agent不重复作业或自动重试。

## 禁止覆盖、反馈与验收

旧282/300基线、六组消融、旧权重/数据、native负例和源码快照、goal_prefix预检、结构样机及学生入口短检全部保留。首次运行目录存在即拒绝，恢复需逐单元校验。

反馈输出根、退出状态和console日志，并保留pipeline-plan.json，两银行plan/report/independent-review及units，两训练plan/report、epoch单元和candidate.pt，学生执行plan/report/independent-review及audit单元；中途停止反馈最后阶段和完整错误。

Agent先核身份、SHA、完成状态、112/实际查询/300分母及检查点，再分析内部留出和真实闭环。学生全局严格到达率>70%且碰撞率<10%，S4/S8各自门槛单列，只有全局及两区均过才all_targets_met。比较旧282成功集及新283教师逐例得失、完整车体余量、末位姿、路径/泊车时间/跟踪误差和感知/网络/MPC时延。300仍是开发集；多seed和论文未调参留出另立计划。
