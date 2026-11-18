# LT-20261114-spatial-encoding-ab · 感知BEV位置编码配对训练

状态：两臂训练与完整300×2原生闭环评测均已完成并核验。单seed闭环到达137→233/300、碰撞155→62/300，新增106/丢失10成功；有明显本协议收益但未整体达标，不替换默认模型。开环较差的原结论保留。任务TRACE：T-104637（2026-11-14）。

## 目的与唯一主要变量

比较同架构net-v2的spatial_encoding=none与sine_2d；后者只给attention key增加固定二维位置。参数名/数量/同seed初值一致。不同输出目录仅用于隔离产物。不是v1→v2架构对比，也不是完整ParkingE2E复现。

主评测链：实际模拟LiDAR/Camera→BEV(image/per_view_v2)→网络原生轨迹→原MPC。禁止GT目标覆盖、运行时安全过滤、专家替换和终端接管。真值仅作离线标签和执行后判分。现有车辆状态、目标输入仍为仿真理想值；不声称定位真实性。

## 固定输入、代码与参数

- Python：`D:\conda\envs\endtoend-parking\python.exe`，Python 3.12，工作目录`D:\program\endtoend Parking`；CPU单线程，不更换依赖。
- 数据：`runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz`（2918条）与`val/val.npz`（300条）；五通道160×160、40×40m、0.25m，dt=0.2s，image/per_view_v2。离线监督允许源专家真值，不改感知数组。
- 两配置：`configs/training/net-v2-perception-control.yaml`、`net-v2-perception-position.yaml`；旧配置不动。
- 两臂各20轮，batch=2，seed=20260827，lr=0.0003，H320，hidden128/base32/4heads，原生停止阈值0.5，既有LT30损失与teacher-forcing调度，collision_loss_weight=0，禁用提前停止与闭环选型，冷启动。每臂29180更新。
- 代码/配置/数据SHA及PyTorch版本由`runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json`冻结；训练启动器核对后才允许运行。报告后有源码/配置变化会拒绝，应先由Agent审查、重新短预检，不手工改SHA。
- 本次数据和执行器仍为履带模型，不训练/验收轮式分支。

## 预计耗时与资源

每臂3个真实batch基本损失更新的短测约1.6～2.3秒/更新，基本训练约13～19小时/臂。正式Trainer还有终点损失、每轮训练/验证自由推理及报告，估计完整两臂顺序运行约35～65小时；这是CPU短测外推，非保证上限。两套300闭环评测另估数小时，最坏每例600步/60次推理，按约0.3～0.4秒/次，仅推理约1.5～2小时/臂，另有MPC与数据处理。不得自动串行追加其他训练。

两臂顺序执行，预留8GB以上可用内存、2GB以上磁盘（输入解压到内存约1.65GB，训练激活和优化器另占用）。CPU较长时间占用；插电、避免休眠。初步B1 predict约0.3秒，不满足现有10ms推理目标；本轮只验证离线算法，不能授予实时部署资格。

## PowerShell命令（按顺序，逐段人工执行）

先初始化环境并核对入口，不在其他Python环境运行：

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
$parkingPython = 'D:\conda\envs\endtoend-parking\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$parkingPreflight = 'runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json'
New-Item -ItemType Directory -Force -Path 'runs/training/spatial-encoding-ab-20261114' | Out-Null
```

1. 先训练control。启动器先核SHA、输入和输出目录；已有control目录时拒绝覆盖。

```powershell
& $parkingPython -u scripts/train_spatial_encoding.py --arm control --preflight $parkingPreflight 2>&1 | Tee-Object -FilePath 'runs/training/spatial-encoding-ab-20261114/control.log'
if ($LASTEXITCODE -ne 0) { throw 'control异常停止；反馈日志，不启动下一臂' }
```

2. control正常完成并出现report.json后，人工执行position：

```powershell
& $parkingPython -u scripts/train_spatial_encoding.py --arm position --preflight $parkingPreflight 2>&1 | Tee-Object -FilePath 'runs/training/spatial-encoding-ab-20261114/position.log'
if ($LASTEXITCODE -ne 0) { throw 'position异常停止；反馈日志' }
```

3. 两臂训练均完成后，人工执行同300验证任务的原生闭环（原容差、600步、每10步重规划、seed0、head选全部300）。两条命令均属后续人工阶段，不由Agent自动启动：

```powershell
$parkingVal = 'runs/verification/surround-target-rebuild-lineage-20261027/val/val.npz'
if (Test-Path -LiteralPath 'runs/training/spatial-encoding-ab-20261114/control-closed-loop.json') { throw '闭环报告已存在，禁止覆盖' }
& $parkingPython -u scripts/run_closed_loop.py --source network --data $parkingVal --model runs/training/spatial-encoding-ab-20261114/control/last.pt --samples 300 --selection head --steps 600 --replan-every 10 --seed 0 --safety-mode none --output runs/training/spatial-encoding-ab-20261114/control-closed-loop.json 2>&1 | Tee-Object -FilePath 'runs/training/spatial-encoding-ab-20261114/control-closed-loop.log'
if ($LASTEXITCODE -ne 0) { throw 'control闭环异常；反馈日志' }
if (Test-Path -LiteralPath 'runs/training/spatial-encoding-ab-20261114/position-closed-loop.json') { throw '闭环报告已存在，禁止覆盖' }
& $parkingPython -u scripts/run_closed_loop.py --source network --data $parkingVal --model runs/training/spatial-encoding-ab-20261114/position/last.pt --samples 300 --selection head --steps 600 --replan-every 10 --seed 0 --safety-mode none --output runs/training/spatial-encoding-ab-20261114/position-closed-loop.json 2>&1 | Tee-Object -FilePath 'runs/training/spatial-encoding-ab-20261114/position-closed-loop.log'
if ($LASTEXITCODE -ne 0) { throw 'position闭环异常；反馈日志' }
```

正式比较用两臂原生`last.pt`，不能改用各自best/deployment、不能调停止阈值挑结果。runner生成的report.json是其best/校准报告，不能冒充last.pt的配对评测；原生质量以第3步为准。

## 正常进度与成功标志

- 每轮打印epoch x/20、train/val、自由推理指标，约几十分钟一轮，首轮启动/解压可能更慢。进程仍运行但未到一轮时不自动视为卡死。
- 每臂输出best.pt、last.pt、history.json、report.json、曲线；last.pt epoch=19，history完整20轮且各29180更新。
- 闭环逐例打印[1/300]…[300/300]并导出JSON。报告完成只代表运行完成，不代表质量通过。
- 3更新预检predict_length=1是未训练模型现象；两步smoke超时/零碰撞不计质量。

## 异常停止、恢复与重跑

- OOM、非有限损失、异常栈、配置/SHA拒绝时停止，保存日志与现有目录，先反馈Agent诊断，不自动减batch或更换数据。
- 人工Ctrl+C后，若有last.pt且无完成report，可在完全相同代码/配置下显式恢复（从最近完整epoch继续，保留优化器与随机调度）：

```powershell
& $parkingPython -u scripts/train_spatial_encoding.py --arm control --preflight $parkingPreflight --resume 2>&1 | Tee-Object -Append -FilePath 'runs/training/spatial-encoding-ab-20261114/control.log'
if ($LASTEXITCODE -ne 0) { throw '恢复失败；保留现场并反馈' }
```

position恢复只把arm/log改为position。没有last.pt或已存在完成报告时启动器拒绝恢复。不能复制另一臂checkpoint恢复。重跑需由Agent准备新目录/成对配置和新预检；不删除旧目录。闭环不支持中途续跑，失败现场保留后由Agent提供新报告路径重跑，不覆盖残缺报告。

## 禁止覆盖与反馈文件

旧LT29/30及LT31～46产物、任何既有模型、历史配置/数据禁止覆盖。本次两个正式子目录也禁止无--resume重复启动。

完成或异常后反馈：本计划任务名、执行到哪一步、退出码、两臂日志、history.json、report.json、last.pt、两套closed-loop.json/log所在目录。无需上传整个数据集，保留本机文件供Agent核验。

## Agent后续验收

先核代码/输入SHA、checkpoint配置/epoch/步数、20轮分母及300唯一任务身份；比较同任务新增/丢失成功、碰撞、振荡、位置/航向和时延，按场景/机动拆分。碰撞下降不能以停住不走冒充收益；新增成功不能掩盖旧成功退化。此单seed试验只筛选方向，不宣称统计稳定性；有一致收益后再单独规划多seed/独立测试与历史保持验收。不开启GT补偿、不更换默认生产模型。


## 2026-11-16 · control产物复核

原control目录保留不重跑：history完整20轮，last.pt epoch19、全部优化器step=29180，原生stop0.5，best与last权重一致；代码/输入SHA匹配预检，2918训练/300验证分母一致。部署副本阈值0.23，不用于配对主评测。report的开环ADE0.296688m/FDE0.348064m不能当作实际到达/碰撞率；无独立退出码记录，但完成报告、历史、checkpoint和必需产物齐全。审查证据：`runs/verification/spatial-encoding-control-review-20261116/review.json`。position启动前身份预检通过，未自动启动下一臂。


## 2026-11-16 · 用户授权Agent代跑position

用户在确认下一臂后明确要求继续执行，适用长任务代跑例外。启动前核无既有position模型目录/检查点；使用指定conda、单线程与同一冻结预检。初次Start-Process尝试仅写导入提示，未达到身份检查标记，无退出记录；随后改为持续执行会话92142，PID登记33972，日志确认Modules loaded与Identity checks passed后进入20轮训练。跨执行调用的Get-Process不能找到该PID，但持续执行会话尚未返回退出；不单凭跨调用PID查询判定训练结束。

日志：`runs/training/spatial-encoding-ab-20261114/position.log`。执行包装器为同目录`position_launch_20261116.py`，未修改冻结训练源码；`position-launch.json`登记身份/进程/启动时间，正常结束或Python异常将写`position-exit.json`，中途硬终止可能无退出记录。最终是否完成仍须同时核history、checkpoint和report。第一轮前没有checkpoint或epoch日志不能当作完成或失败；原control保留，未启动后续闭环或其他作业。


## 2026-11-17 · 两臂训练完成复核

position执行会话92142已返回exit0，启动14:35:00、结束22:51:15（2026-11-16），耗时8小时16分15秒。两臂均20轮、last epoch19、优化器step29180、原生stop0.5；2918/300分母、冻结源码/数据SHA、权重有限性、历史与报告及必需产物通过核验。审查证据：`runs/verification/spatial-encoding-paired-training-review-20261117/review.json`。

按预先约定的末轮监控口径，对照ADE/FDE为0.296688/0.348064m，位置组为0.355761/0.449189m（误差+19.91%/+29.05%）。位置组best_epoch=16，与last不同，不能用其best/deployment报告替换last配对；这些是保存的末轮验证监控，不冒称新跑的独立全量评测。日志collision=0为关闭的碰撞损失，不是实际碰撞率。当前单seed未显示开环收益；300原生闭环未运行，未自动启动后续长任务或替换默认模型。


## 2026-11-17 · 两个原生last的统一开环复算

同一300条val、36248有效点、batch2、CPU单线程，两个epoch19/stop0.5模型经scripts/eval_openloop.py独立重算。对照ADE/FDE/yawMAE为0.296688m/0.348064m/0.191417rad，位置组0.355761m/0.449189m/0.218034rad（误差+19.91%/+29.05%/+13.90%）；本次推理113.63/125.25ms仅作单次计时参考。输出runs/verification/spatial-encoding-paired-training-review-20261117/last-openloop/report.json。末轮训练损失1.65961→1.54352、停止头触发率289/300→293/300，但长度MAE66.93→77.81点；不能视作到达或停车改善。当前局部Key位置编码未显示主要开环指标收益，不替换默认模型；并非对ParkingE2E完整方法的否定。闭环仍未运行。
