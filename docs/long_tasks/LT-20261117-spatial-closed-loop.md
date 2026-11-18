# LT-20261117-spatial-closed-loop · 位置编码完整闭环收益判断

状态：完整完成600回合，2026-11-17 12:03:07正常退出0；两臂300分母/任务配对及源码、输入、checkpoint身份核验通过。本协议单seed显示明显闭环收益，但碰撞和旧成功回退仍不合格，不晋升默认模型。

## 目的、输入与固定参数

唯一主要变量：net-v2的spatial_encoding=none/sine_2d。比较实际到达、碰撞、振荡及逐任务恢复/回退，检验开环较差的候选是否仍有闭环收益。

- 工作目录：`D:\program\endtoend Parking`；解释器`D:\conda\envs\endtoend-parking\python.exe`，Python3.12，CPU单线程。
- 验证输入：`runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz`，300任务。实际模拟感知image/per_view_v2，旧履带契约，理想状态/指定目标，非轮式或实车验证。
- 对照：`runs/training/spatial-encoding-ab-20261114/control/last.pt`，SHA256 `00825206804fea376251a79d7789c31dc86806e8a28dbde1aa3bbecc6837a4f5`。
- 候选：同目录`position/last.pt`，SHA256 `62822c50cafc2213820d85ecf0b6c6412129b07ae5df72df08433b538c6f6647`。
- 两者均epoch19、原生stop0.5。不能换best/deployment，不校准阈值、不训练。
- 参数：samples300，selection=head，max_steps600，replan_every10，control_seed0（逐任务实际seed=index），safety_mode=none；原MPC与车位容差，GT仅生成模拟传感器和执行后判分，不用于修正轨迹或控制。不启用动态事件，沿用已有正式协议。
- 源码/数据版本：`runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json`中冻结SHA；预检时已重新验证匹配。逐任务原始报告与两模型SHA进一步登记在`runs/verification/spatial-encoding-closed-loop-pilot-20261117/paired-review.json`。

## 已完成预检与预计耗时

已有`scripts/run_closed_loop.py`入口完整执行4任务×2臂、每例仍为600步预算，两份JSON均completed且原始配置/任务元数据/车辆身份一致。控制25.800秒、候选22.089秒；乘300/4约59.86分钟。仅S1四例，其他场景更易耗尽600步，保守预计完整两臂约1～2小时，负载变化可更长。按小时级边界交人工执行，不能用分批/后台启动规避。

预留约4GB以上可用内存（NPZ感知数组解压约0.15GB，模型/仿真/依赖另占用，未测峰值）与100MB以上磁盘用于汇总日志和JSON，不保存全量逐步状态。顺序执行两臂，不同时运行其他评测。脚本无逐例断点保存，仅日志持续更新，最终写完整JSON。

## PowerShell执行命令

初始化并检查版本（命令只校验，随后再人工执行评测）：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $parkingPython -c "import json; from pathlib import Path; from scripts.preflight_spatial_encoding import ROOT,sha256; r=json.loads((ROOT/'runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json').read_text(encoding='utf-8')); assert all(sha256(ROOT/k)==v for k,v in r['code_sha256'].items()); assert all(sha256(x['path'])==x['sha256'] for x in r['inputs'].values()); p=json.loads((ROOT/'runs/verification/spatial-encoding-closed-loop-pilot-20261117/paired-review.json').read_text(encoding='utf-8')); assert all(sha256(ROOT/k)==v for k,v in p['manifest'].items()); print('Identity checks passed')"
if ($LASTEXITCODE -ne 0) { throw '身份变化，停止并反馈Agent；不得修改SHA绕过' }
$parkingFull = 'runs/verification/spatial-encoding-closed-loop-full-20261117'
if (Test-Path -LiteralPath $parkingFull) { throw '完整批次目录已存在，保留现场并反馈Agent' }
New-Item -ItemType Directory -Path $parkingFull | Out-Null
```

先control，退出0且生成完整JSON后，再人工运行position：

```powershell
& $parkingPython -u scripts/run_closed_loop.py --source network --data runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz --model runs/training/spatial-encoding-ab-20261114/control/last.pt --samples 300 --selection head --steps 600 --replan-every 10 --seed 0 --safety-mode none --output "$parkingFull/control.json" 2>&1 | Tee-Object -FilePath "$parkingFull/control.log"
if ($LASTEXITCODE -ne 0) { throw 'control异常，停止，不运行下一臂' }
```

```powershell
& $parkingPython -u scripts/run_closed_loop.py --source network --data runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz --model runs/training/spatial-encoding-ab-20261114/position/last.pt --samples 300 --selection head --steps 600 --replan-every 10 --seed 0 --safety-mode none --output "$parkingFull/position.json" 2>&1 | Tee-Object -FilePath "$parkingFull/position.log"
if ($LASTEXITCODE -ne 0) { throw 'position异常，停止并反馈Agent' }
```

## 正常进度与成功标志

每个完整回合后打印`[n/300]`、实际成功/失败、位置/航向误差、步数与推理时间。每臂最终报告status=completed、episodes=300、selected_indices为0到299不重不漏。两臂成功率不同不属于程序异常。正常退出不等于修改有收益。

## 异常停止与恢复

遇异常栈、身份拒绝、内存不足或日志明显停止且进程退出时先反馈日志；不要自动改步数、阈值、模型或重启。需要停止时Ctrl+C，保留全部文件。无逐例恢复功能：由Agent确认故障与已完成臂身份后，提供独立新目录重跑失败臂；不能覆盖原现场或拼接重复任务充当一次完整评测。

禁止覆盖：旧模型、预检、pilot、两组训练与历史评测全部只读；本次完整批次目录禁止重复使用。不要重复启动同一臂，control已完成时不无故重跑。

## 反馈与Agent验收

反馈运行到哪一臂、退出码、control/position JSON与日志路径。Agent先核源码/模型/数据SHA、参数、分母、每任务ID/初态/目标/容差/seed配对；重新从逐例success/collision/failure统计总量，并按场景/机动拆分。报告新增与丢失成功、碰撞新增与消除、共同成功任务的耗时/误差/跟踪变化。

不把停住代替碰撞当到达改善，不用少量成功样例掩盖回退，不调整原验收标准。比较实际百分点差与全部退化，单seed结果只支持该协议下的效果；整体是否明显获益、多seed稳定性及默认模型晋升分别报告。pilot的4/4与0碰撞不得外推成完整结果；此前ADE/FDE退化与此次闭环结果同时保留。


## 启动记录

用户已在代跑确认选项中明确授权。执行包装器仅放runs下，不修改冻结源码；启动前源码、数据、模型与pilot报告SHA核验通过。日志`runs/verification/spatial-encoding-closed-loop-full-20261117/evaluation.log`，launch.json登记PID/配置，正常或异常结束写exit.json。当前先control再position，尚未完成，不以4任务pilot作为总体结论。

## 2026-11-17 · 完成结果

开始11:18:06、结束12:03:07，完整约45分钟。对照到达137/300、碰撞155/300、振荡8；位置组到达233/300、碰撞62/300、振荡5，成功率+32个百分点，碰撞率-31个百分点。逐任务新增106成功、丢失10成功，净增96。S6仍31/44成功但碰撞9→13，S8两臂均0/11成功/11碰撞；不以总量收益掩盖退化。输入image/per_view_v2，none，无运行时GT补偿。

`paired-review.json`重算原始报告success/collision/failure计数，核300唯一任务/元数据/车型/原容差与参数、冻结源码/输入/权重SHA及退出状态。无逐步状态归档独立物理重放，单seed、已见验证集，不宣称实车、轮式或多seed稳定性。报告位于`runs/verification/spatial-encoding-closed-loop-full-20261117/paired-review.json`；未替换默认模型或启动下一训练。
