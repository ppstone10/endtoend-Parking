# LT-20261123 · 共享泊车网络 CUDA 预检与 CARLA 第二步

状态：**本机设备对照和 S4 同卡旁路预检已完成；CARLA 正式闭环为草案／尚不可运行**。

## 复现设备对照

唯一主要变量为模型执行设备。固定 2026-11-23 已审核教师库、坐标阶段冻结检查点、前四个合格拟合查询、FP32、batch 4、Adam 和 teacher forcing 1。正式评分权重使用独立效果门禁。入口不保存更新后的模型。

以下在 `D:\program\endtoend Parking` 执行。使用项目规定的 conda Python。独立目录已安装时可跳过安装；每次测量使用新的输出目录。

```powershell
$py = 'D:\conda\envs\endtoend-parking\python.exe'
$gpuPackages = Join-Path (Get-Location) 'runs/tmp/cuda-torch-2.13.0-cu130'
if (-not (Test-Path -LiteralPath "$gpuPackages/torch-2.13.0+cu130.dist-info")) {
    & $py -B -m pip install --no-deps --no-cache-dir --only-binary=:all: --target $gpuPackages --index-url https://download.pytorch.org/whl/cu130 'torch==2.13.0+cu130'
    if ($LASTEXITCODE -ne 0) { throw 'CUDA wheel 安装失败' }
}
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $gpuPackages
    & $py -B -c 'import torch; print(torch.__version__, torch.__file__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
    if ($LASTEXITCODE -ne 0) { throw 'CUDA 探测失败' }
    $source = 'runs/verification/shared-neural-student-stratified-20261123'
    $output = "runs/diagnostics/shared-planner-device-$(Get-Date -Format yyyyMMdd-HHmmss)/cpu-cuda.json"
    & $py -B -m experiments.shared_planner_device_benchmark --cuda --cuda-graph --bank "$source/teacher-bank" --checkpoint "$source/coordinates/candidate.pt" --output $output
    if ($LASTEXITCODE -ne 0) { throw '设备对照失败' }
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
```

Wheel 下载约 1.9 GB。设备对照为分钟级短任务。反馈 `cpu-cuda.json`，核对设备路径、输入 SHA、原生预测/停止/评分差值、实际选头、训练和推理 P50/P95 及显存峰值。Graph 仅捕获 batch 1 的固定形状推理，模型或输入尺寸改变后重新构造。现有教师库、坐标权重、评分权重和 CPU 实验根目录不得覆盖。报告存在时换新路径。CUDA 初始化或显存分配失败时记录报错和当时 `nvidia-smi`，使用已有 CPU 报告继续分析。

本机实测共享网络单帧 P95 约为 CPU 159 ms、普通 CUDA 1323 ms、CUDA Graph 50 ms。换帧复查的 Graph 与普通 CUDA 原生轨迹坐标差为 0。相同 batch 4 的训练当前继续使用 CPU，Adam 更新 P50 为 CPU 1.89 s、普通 CUDA 3.81 s。CUDA 内存峰值见 [设备对照报告](../../runs/diagnostics/shared-planner-device-20261123-104525/cpu-cuda-graph.json)。

## S4 同卡短测

CPU 与 CUDA Graph 分别从同一 v0.9.1 地图、两份冻结权重和预设倒车设置开始，物理 20 Hz，每秒推理一次。四头网络在取得同步帧后，BEV、规划和 MPC 的合计 P95 从 232 ms 降至 96 ms，19 个计时样本均未超过 100 ms。两次现场独立采集，目标通道正格数的最大逐帧差为 10。时延口径从同步帧可用开始，正式 10 Hz 闭环资格仍待独立测试。实测设置、缩放和样本见 [CARLA CUDA 记录](../../runs/diagnostics/shared-planner-device-20261123-104525/carla-cuda-graph.json) 与 [对照](../../runs/diagnostics/shared-planner-device-20261123-104525/carla-comparison.json)。

在同版 Windows CARLA 预编译运行版启动独立端口后，将 `PYTHONPATH` 加入上节 CUDA wheel 的目标目录及同版 CARLA Python wheel 的解包目录。运行 [S4 短测入口](../../runs/diagnostics/carla-stage2-feasibility-20261123-101302/benchmark.py)，显式指定 `--port`、`--device cuda-graph` 和新的 `--output` 文件。程序会切换该 CARLA 会话的地图。该短测从预设倒车获取观测，方向和速度由预设控制。默认 400 步耗时分钟级，包含地图初始化和图捕获。

## 后续实验与启动条件

1. **共享评分头。** 冻结已通过内部坐标关口的候选，从已审核学生库按父任务复核误选。CPU 正式评分初始留出 21 到达、4 碰撞，最低损失权重为 20 到达、5 碰撞。S3 新增两个碰撞，S1、S5、S8 各丢一个到达。下一配方只改变评分方法，使用独立目录，保留既有总体、S4/S8 和闭环门槛。通过内部选头后再准备独立正式评测。[学生训练与选头诊断](../reviews/2026-11-23-shared-neural-student-training.md)
2. **CARLA 感知。** 固定模型、地图和目标位姿，先使用同一批 S4 原始帧对比现有灰度目标通道与新 RGB 目标提取。加入标线、停线、亮背景、空场和已知有碰撞几何的障碍物。用独立标注计算漏检、误检、几何定位与原生预测末端误差。真值只用于评分。既有灰度目标通道在现场约 98% 格子为正。
3. **CARLA 轮式闭环。** 感知有效后，先标定轮式速度、转向、制动、同帧位姿和控制参考点，用已知可行参考在 S4 跟踪并验证碰撞记录，再用冻结合格模型执行 S1/S4 小样本闭环。端到端时延按规划与控制各自周期测量，报告 P50/P95 和超时。成功、碰撞、终点位置与姿态、未知区域、接管和超时使用正式规范。
4. **整矿与噪声。** 小样本验收通过后扩大至 S1–S8，S9 使用项目路线单列。保存地图与模型哈希、输入契约、种子、逐回合日志、终点/碰撞数据、资源占用和失败分类。现有 CPU S4 单回合基准外推至 300 回合约 70–210 分钟，整矿布局和控制频率会改变估计。正式矩阵在入口、样例、耗时和恢复步骤齐备后另立可运行长任务。

评分改进、RGB 目标提取、正式轮式接入和整矿 runner 目前缺可验收入口。正式批量命令、输出目录、恢复点及预算随对应长任务补齐。
