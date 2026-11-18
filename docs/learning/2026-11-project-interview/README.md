# 2026年11月项目理解评估复习档案

归档日期为2026-11-14。本轮38道计分题已完成，总分 **56/100**。题目、原始作答、追问、参考答案、源码证据和历史得分分别保存，方便重新学习和用新题复测。

## 从这里开始

- [38题问题、你的回答与参考答案](questions-and-answers.md)。每题先展示题目，作答原文与参考答案分别折叠。
- [35条相关作答消息集中存档](responses.md)。同一消息回答多题时保留全文，R编号按相关作答顺序排列。
- [核心概念复习笔记](concepts.md)。补齐CNN/GRU、checkpoint、mask、Stop Head和三个时间周期等教学内容。
- [五维评估及后续学习计划](../../reviews/2026-11-14-interview-assessment.md)。包含模块等级、未知能力及完整逐题评分。
- [原项目知识图谱与代码索引入口](../../reviews/2026-11-06-interview-knowledge-map.md)。

## 记录边界

题干与追问为语义完整整理，包含数值、场景及考查条件，并非聊天逐字导出。用户相关作答按聊天可见正文存档，保留错字和当时的错误理解，Markdown转义按显示文字保存。共35条作答消息映射到38题，不能将消息数当题数。独立教学问答及不计分确认未全部逐条转录，其核心解释归入概念笔记。

历史得分保持原样。讲解后回答正确的练习反映学习进展，不能回填为最初独立作答得分。以后复测应另记日期、是否查代码、使用的新例子和新分数。

## 五维结果

| 维度 | 得分 |
|---|---:|
| 算法原理 | 12.5/20 |
| 项目架构 | 10.5/20 |
| 代码实现 | 10/20 |
| 问题定位与实验设计 | 14.5/25 |
| AI辅助开发与工程验证 | 8.5/15 |
| 合计 | 56/100 |

## 优先复习

| 容易混淆的内容 | 对应题目 | 复习时应能独立说清 |
|---|---|---|
| CNN的输入通道、卷积核与批量维 | [Q4](questions-and-answers.md#q04)、[Q5](questions-and-answers.md#q05) | 一次卷积读取哪些数、参数量、输出形状 |
| context、previous和hidden | [Q6](questions-and-answers.md#q06)、[Q29](questions-and-answers.md#q29) | 三者来源、维度、更新周期 |
| 标签mask与推理停止头 | [Q7](questions-and-answers.md#q07)、[Q9](questions-and-answers.md#q09)、[Q36](questions-and-answers.md#q36) | 81～120预测点是否发出、是否直接被坐标损失监督 |
| 验收函数与重新训练 | [Q17](questions-and-answers.md#q17)、[Q18](questions-and-answers.md#q18) | 固定输入手算、正反例、正式调用数据核对 |
| MPC求解和三个周期 | [Q27](questions-and-answers.md#q27)、[Q28](questions-and-answers.md#q28) | 控制序列/参考位姿、0.1s控制/1s重规划 |
| 梯度与参数 | [Q31](questions-and-answers.md#q31) | backward、clip、step分别改变什么 |
| 碰撞检查的真实实现 | [Q21](questions-and-answers.md#q21) | 从入口追到圆矩形几何，不凭注释猜测 |
| 模拟相机、BEV与实车能力 | [Q23](questions-and-answers.md#q23)、[Q33](questions-and-answers.md#q33)、[Q38](questions-and-answers.md#q38) | 输入契约、信息来源、GT辅助贡献 |
| 评测可信与因果边界 | [Q12](questions-and-answers.md#q12)、[Q24](questions-and-answers.md#q24)、[Q25](questions-and-answers.md#q25)、[Q34](questions-and-answers.md#q34)、[Q37](questions-and-answers.md#q37) | 分母、身份、实际输出、配对保持、控制变量 |

## 全题索引

维度简称为原理、架构、代码、诊断、工程。每行链接直接到对应题目，得分为当时记录。

| 题号 | 维度 | 内容 | 得分/满分 |
|---|---|---|---:|
| [Q01](questions-and-answers.md#q01) | 架构 | 整体数据流与专家职责 | 3/6 |
| [Q02](questions-and-answers.md#q02) | 原理 | Hybrid A*状态、运动扩展与碰撞 | 2/3 |
| [Q03](questions-and-answers.md#q03) | 原理 | 方向代价、启发式与解析连接 | 1.5/3 |
| [Q04](questions-and-answers.md#q04) | 代码 | CNN三层卷积的张量形状 | 0/2 |
| [Q05](questions-and-answers.md#q05) | 原理 | 第二层卷积的一个输出格 | 1/2 |
| [Q06](questions-and-answers.md#q06) | 代码 | GRU隐藏状态的生命周期 | 0/2 |
| [Q07](questions-and-answers.md#q07) | 原理 | 停止头怎样选择输出长度 | 0.5/2 |
| [Q08](questions-and-answers.md#q08) | 架构 | 整体平移与局部坐标 | 2/2 |
| [Q09](questions-and-answers.md#q09) | 代码 | mask怎样参与坐标损失 | 1.5/2 |
| [Q10](questions-and-answers.md#q10) | 原理 | 恢复样本的状态和标签 | 2/2 |
| [Q11](questions-and-answers.md#q11) | 原理 | 为什么聚合原专家与恢复样本 | 2/2 |
| [Q12](questions-and-answers.md#q12) | 诊断 | 验证数据隔离与损失/闭环差异 | 1/3 |
| [Q13](questions-and-answers.md#q13) | 原理 | MPC输入、输出与滚动执行 | 1.5/2 |
| [Q14](questions-and-answers.md#q14) | 架构 | 履带与轮式的运动差异 | 2/2 |
| [Q15](questions-and-answers.md#q15) | 诊断 | 参考安全但实际碰撞的诊断 | 2/3 |
| [Q16](questions-and-answers.md#q16) | 工程 | 给AI的局部修复指令 | 3/4 |
| [Q17](questions-and-answers.md#q17) | 工程 | 损失函数小样本验收 | 1/3 |
| [Q18](questions-and-answers.md#q18) | 工程 | 函数正确与训练接入正确 | 1/2 |
| [Q19](questions-and-answers.md#q19) | 代码 | 具体局部坐标转换 | 2/2 |
| [Q20](questions-and-answers.md#q20) | 诊断 | BEV尺度与泛化混杂 | 2/2 |
| [Q21](questions-and-answers.md#q21) | 代码 | 碰撞检测调用链阅读 | 1/4 |
| [Q22](questions-and-answers.md#q22) | 原理 | teacher forcing与自由反馈 | 1/1 |
| [Q23](questions-and-answers.md#q23) | 工程 | BEV一致性调查上下文 | 2/4 |
| [Q24](questions-and-answers.md#q24) | 诊断 | 两份成功率报告的可信比较 | 2/4 |
| [Q25](questions-and-answers.md#q25) | 诊断 | 专家索引误差与实际发出末点 | 0.5/3 |
| [Q26](questions-and-answers.md#q26) | 原理 | 差速模型单步可行性 | 1/3 |
| [Q27](questions-and-answers.md#q27) | 代码 | CEM求解源码阅读 | 1.5/3 |
| [Q28](questions-and-answers.md#q28) | 架构 | 三个时间接口 | 0/3 |
| [Q29](questions-and-answers.md#q29) | 代码 | 条件与解码输入形状 | 1.5/2 |
| [Q30](questions-and-answers.md#q30) | 代码 | horizon与mask数据准入 | 2/2 |
| [Q31](questions-and-answers.md#q31) | 代码 | 验证时是否更新权重 | 0.5/1 |
| [Q32](questions-and-answers.md#q32) | 架构 | 履带标签向轮式迁移 | 2/2 |
| [Q33](questions-and-answers.md#q33) | 架构 | 模拟感知、CNN输入与真实部署边界 | 1.5/5 |
| [Q34](questions-and-answers.md#q34) | 诊断 | 固定与滚动参考的归因 | 2.5/3 |
| [Q35](questions-and-answers.md#q35) | 工程 | 代码身份与小时级任务 | 1.5/2 |
| [Q36](questions-and-answers.md#q36) | 诊断 | 监督前缀与实际发出前缀 | 1.5/3 |
| [Q37](questions-and-answers.md#q37) | 诊断 | 同状态参考替换对照 | 2/3 |
| [Q38](questions-and-answers.md#q38) | 诊断 | 专家分支能否认证BEV | 1/1 |

## 如何复习

1. 先选一个薄弱主题，只看题目，不展开答案，用自己的话解释。
2. 展开当时作答，找出自己在哪个对象或条件上混淆。
3. 展开参考答案，沿源码入口核对一个具体符号，记下输入、输出、单位和调用者。
4. 换数值或换同类情形再回答，明确哪些判断已证实、哪些需要实验。
5. 用新记录保存复测日期、是否受提示、代码证据和结果，保持本轮原记录可追溯。

[远距振荡问题](../../issues/ISSUE-20261111-01-distance-oscillation.md)继续保持待调查。本档案记录学习评估，不表示该问题已经解决。

