# 共享泊车网络 CPU 与 CUDA 对照

## 元数据

- 前缀 `NN-DEVICE`
- 完整档，已采纳于 2026-11-23

## 目标

在指定的 conda Python 下，用冻结的共享网络权重和已审核的教师监督测量运行代价和数值一致性，为第二步仿真选择设备。

## 非目标

正式训练提速、泊车效果评定和闭环认证使用独立实验。共享策略的行为门禁见 [共享神经规划规范](shared_neural_planner.md)。

## 边界与约束

CUDA wheel 加载仅作用于显式设置其路径的进程。稳定对照使用 batch 4 训练和 batch 1 推理。CUDA Graph 依赖固定尺寸、固定设备和串行调用。

## 行为与验收

- **NN-DEVICE-001**。设备由调用者显式选 CPU，或选择同一进程内的 CPU 与 CUDA 对照。CUDA 不可用时退出并报错。项目可通过工作区独立目录加载 CUDA wheel，既有 conda 包、CPU 运行目录和冻结检查点保持可用。
- **NN-DEVICE-002**。两设备使用同一已审核坐标监督库、同一四头权重、同一批大小、同一精度和输入。在计时前比较裁剪前位置、停止与评分输出，记录输出差异和选头。训练、推理分别预热，CUDA 在计时区间边界执行同步。训练测前向、损失、反向、梯度裁剪和 Adam，推理测单帧原生预测。报告包含 P50/P95、样本数、环境身份与 CUDA 峰值显存。
- **NN-DEVICE-003**。预检训练只更新内存副本，输出只记诊断报告。输出文件已存在时拒绝覆盖。模型效果、评分头门禁、真实 CARLA 同卡时延和实车适用性使用各自的独立证据。
- **NN-DEVICE-004**。CUDA Graph 是固定尺寸单帧推理的可选执行方式。每次调用更新 BEV、目标和车态，保留原权重、选头与停止规则。对照使用两组不同输入核对原生轨迹，再测包含传输和输出读取的推理时延。模型更换或输入尺寸变化时需重新构造图。

## 追溯

| 规范 | 验收入口 | 实现 | 状态 |
| --- | --- | --- | --- |
| NN-DEVICE-001 | CLI CPU、CUDA 探测 | `shared_planner_device_benchmark.run` | ✅ 两设备实测通过，CPU wheel 请求 CUDA 退出 1 |
| NN-DEVICE-002 | 已审核真实监督的短对照 | `shared_planner_device_benchmark.measure` | ✅ FP32 输出和选头对齐，已记录同步时延与显存 |
| NN-DEVICE-003 | 两次尝试使用同一路径，核对冻结权重摘要 | `shared_planner_device_benchmark.run` | ✅ 重复输出退出 1，冻结摘要校验通过 |
| NN-DEVICE-004 | `--cuda --cuda-graph`，两组输入原生预测对照 | `CudaGraphTrajectoryPredictor.predict` | ✅ 两个输入交替执行，原生轨迹最大坐标差为 0 |
