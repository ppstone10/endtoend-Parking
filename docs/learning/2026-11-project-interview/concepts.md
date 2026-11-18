# 核心概念复习笔记

本文件整理评估期间反复讨论的知识，作为38题参考答案的补充。它是教学归纳，不是逐字聊天记录。[回到复习索引](README.md)。涉及默认行为时指v1及原生网络＋履带MPC链路，显式候选和其他checkpoint配置应另查身份。

## 一张BEV如何变成轨迹

以hidden_dim128、批量2、160×160输入为例。

| 阶段 | 形状 | 含义 |
|---|---|---|
| BEV | (2,5,160,160) | 每个样本有占据、高度、密度、目标、车体五通道 |
| 卷积1 | (2,32,80,80) | 32个核，各跨全部5个输入通道 |
| 卷积2 | (2,64,40,40) | 每个核跨32个通道 |
| 卷积3 | (2,128,20,20) | 128张特征图 |
| 平均池化/展平 | (2,128) | 每张20×20特征图取平均 |
| 拼接局部目标和v/omega | (2,133) | 128+3+2 |
| condition投影 | (2,128) | context |
| context+previous | (2,131) | previous是上一个点的3个坐标 |
| input_projection | (2,128) | decoder_input |
| GRUCell | (2,128) | 新hidden，另有旧hidden输入 |
| point_head | (2,3) | 当前步x/y/yaw |
| 全部H步堆叠 | (2,H,3) | 同一当前局部系下的绝对位姿序列 |
| stop_logits | (2,H) | 每步的结束判断证据 |

2个样本独立前向，共享参数，训练损失的梯度共同影响这些参数。一个卷积核在全部输入通道的局部窗口做加权和，权重在空间位置间共享。3×3、stride2、padding1对本例偶数宽高减半，并非所有卷积必然减半。多层卷积既组合特征又扩大理论感受野，本例为3、7、15格。下采样与平均池化可能损失位置细节，v2的跳连保留早期空间特征，但实际收益仍需实验。

源码见[model/variants.py](../../../model/variants.py)、[sensor2bev/fusion.py](../../../sensor2bev/fusion.py)。

## Linear的公式与学习参数

Linear(133,128)用128组权重，各读取133个数并加偏置，总参数为133×128+128=17152。公式结构固定，权重与偏置在训练中更新，推理时固定。ReLU将负响应变为0。相同维度的context与hidden仍是不同变量。

训练按batch计算损失，loss.backward()求梯度，clip_grad_norm_按需限制梯度，optimizer.step()用Adam更新权重。微调以已有权重为起点继续训练，完整恢复还涉及优化器与训练状态。模型eval模式和禁用梯度需要分别理解，当前验证循环同时做了相应控制。

源码见[training/trainer.py](../../../training/trainer.py)、[training/checkpoint.py](../../../training/checkpoint.py)。

## GRU里面怎么算

项目调用nn.GRUCell。用u表示本步输入、h表示旧记忆，PyTorch的计算为：

~~~text
r = sigmoid(W_ir u + b_ir + W_hr h + b_hr)
z = sigmoid(W_iz u + b_iz + W_hz h + b_hz)
n = tanh(W_in u + b_in + r ⊙ (W_hn h + b_hn))
h_new = (1-z) ⊙ n + z ⊙ h
~~~

r调节提出候选n时参考多少旧记忆，z调节最终保留多少旧值。门值由输入与旧记忆算出，参数由训练学习。逐分量相乘用⊙表示。例如旧值0.8、候选0.2、z0.9，新值为0.74。

point_head对新hidden做Linear(128,3)，三组加权和分别得到x、y、yaw。新hidden传给下一解码步，同时用于坐标头与停止头。一次预测内context固定，previous与hidden逐步变化。下一次重规划重新由当前context初始化hidden。控制器实际执行的状态更新发生在网络外部。

LSTM有h、c两份状态，以独立遗忘门、输入门和输出门控制记忆及读出。相同输入/隐藏128且带默认偏置时，GRUCell为99072参数，LSTMCell为132096参数，循环单元参数减少25%。这不是全网络参数或运行时间减少25%的保证。

依据为[项目解码器](../../../model/variants.py)、[PyTorch GRUCell公式](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRUCell.html)、[PyTorch LSTMCell公式](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LSTMCell.html)。

## mask、停止头、车辆到达

- 标签mask为(B,H)，有效点为1、占位为0，普通坐标损失按有效点平均。真实坐标为零也可有效。
- 停止头对网络每步给出logit，推理找第一个概率达到阈值的点，保留含该点的前缀。没有越阈点时发全部H点，不由此判断任务无解。
- 专家有效80点不代表网络只会产生80个非零点。网络可能发120点，81～120未受该样本普通坐标损失直接监督，却仍进入参考。
- 当前到达判据检查实际位置与航向，尚不包含速度和保持时间要求。停止头输出不是实际车辆停稳证明。

只讨论普通坐标损失时，把预测/标签/掩码直接手填即可验算，不需训练。固定x标签[1,2]、预测[2,3]，y/yaw0，结果为1。增加三个mask0的占位结果仍为1；第二个有效预测改为4后结果为2.5；有效部分完全正确时为0。现有函数在教学中已实际返回这四个结果。训练入口还需检查真实传入的mask、坐标、样本顺序和dt。

源码见[model/network.py](../../../model/network.py)、[model/variants.py](../../../model/variants.py)、[runtime/termination.py](../../../runtime/termination.py)。

## 三个周期和计算预算

网络参考dt0.2、控制dt0.1、replan_every10是不同参数。51个0.2秒间隔参考点首末跨度10秒，MPC插值成101个0.1秒间隔点。默认控制horizon10约对应1秒预测，每次仅执行首个0.1秒动作。网络每10控制步，即1秒重新采集BEV和预测，未用完的旧参考会被替换。

专家规划还另有搜索墙钟预算与计数上限，校准工具另有单任务子进程预算。闭环max_steps限制执行步数，不是硬实时推理deadline。较远任务可能需要更多行驶时间，搜索难度则还受几何和机动影响。耗尽预算表示预算内未完成，不构成物理无解证明。

源码见[controller/mpc.py](../../../controller/mpc.py)、[runtime/engine.py](../../../runtime/engine.py)、[planner/hybrid_astar.py](../../../planner/hybrid_astar.py)、[dataset/calibration.py](../../../dataset/calibration.py)。

## checkpoint和输入契约

checkpoint保存训练权重、模型名称与配置，训练保存点通常还含恢复训练所需状态。相同CNN+GRU名称不意味着相同权重。单独比较两种输入时固定checkpoint和输入状态，比较两个候选模型时记录各自权重、统一评测条件。

BEV同为5×160×160还要核对通道含义与顺序、resolution/extent、image/geometry目标来源、相机投影版本、坐标及实际生成数值。原始train/val0.25m/格而S9 test0.5m/格，同时改变布局与尺度，不能只归因为新场景能力。

模拟相机直接绘制已知车位，真实图像目标提取、标定和输入分布仍需验证。仿真障碍真值是预先定义的精确几何，专家和安全机制可直接查询，不能把辅助后的全部收益归于网络。真实自主系统也可用地图，其来源和误差需明确。

源码见[training/checkpoint.py](../../../training/checkpoint.py)、[dataset/components.py](../../../dataset/components.py)、[sim/sensor_camera.py](../../../sim/sensor_camera.py)。

## 训练数据与评测证据

train用于更新权重，val用于选型和阈值校准，test用于方案确定后的最终独立评测。val任务的新访问状态用于训练后，原val任务不再提供同样的独立性。DAgger补学习器访问状态，不要求换地图，恢复标签从该状态重新规划。

成功率要同时核对分母、任务ID、跳过失败、输入来源、辅助模式、控制协议、容差、随机种子和源码/模型身份。按任务配对收益与旧成功丢失，联合检查到达、碰撞、余量和效率。源码指纹是旧结果证据的一部分，应与旧源码/报告保留，新版本另立身份。

源码或材料见[dataset/recovery.py](../../../dataset/recovery.py)、[experiments/validation_matrix.py](../../../experiments/validation_matrix.py)、[verification/identity.py](../../../verification/identity.py)、[项目评估报告](../../reviews/2026-11-14-interview-assessment.md)。

## 固定网络参考时，MPC怎样执行

2026-11-14补充。这里假设网络只预测一次，并把经过局部转全局的同一条参考对象交给默认履带MPC，后续不再调用网络更新参考。

参考是一串带dt的期望位姿(x,y,yaw)。MPC接收参考和当前车辆状态，先对齐时间步长、确定参考进度并取H个参考点。默认H10、控制dt0.1秒，对约1秒的控制动作做预测。候选是多串(v,omega)，车辆模型把各串动作转成预测位姿，代价函数比较预测位姿与参考窗口，并惩罚控制量和窗口末端误差。CEM迭代后返回精英控制序列均值，compute只输出首对v、omega。

执行器用首对指令让车辆模型推进0.1秒，得到新的实际状态。下一控制周期仍使用同一条固定参考，窗口进度前移，以新实际状态再次求解和执行。固定参考意味着网络不更新，MPC反馈控制仍每周期更新。参考接近末尾时不足H点的窗口用末点填充，闭环根据实际目标误差、碰撞和步数上限终止。

网络参考表达希望车怎样走，MPC预测表达候选控制会让车怎样走，实际轨迹是执行后得到的状态记录。三者应分别保存，跟踪只会尽量靠近参考，不能把参考点直接当实际执行点。

只作动作含义的手算示例，车辆在(0,0,0)，若用v=1m/s、omega=0执行0.1秒，默认模型得到(0.1,0,0)。这不是一次实际CEM求解结果。真正控制值由整段窗口、权重、限幅和求解过程共同决定。

源码见[MPC.compute与参考处理](../../../controller/mpc.py)、[MpcVehicleExecutor.propose](../../../runtime/execution.py)、[差速车辆推进](../../../sim/vehicle_model.py)、[闭环终止与记录](../../../runtime/engine.py)。

