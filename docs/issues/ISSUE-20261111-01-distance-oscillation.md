# ISSUE-20261111-01 远距任务振荡增幅集中于 S1/S6

登记日期为2026-11-11。状态为待调查，用户要求暂缓处理，当前继续项目理解评测。

## 已确认的现象

调查对象是LT32正式配对评测的native分支，共300个验证任务。模型为 `runs/training/lt31-terminal-hold-20261027/control/last.pt`，net-v1，image target、per_view_v2、hidden_dim128、max_horizon320、网络dt0.2秒。执行协议为MPC dt0.1秒、每10步重规划、最多600步，无安全辅助。远距按起点到目标的直线距离至少15m划分，共53个任务，其余247个任务。

| 距离组 | 任务数 | 到达 | 碰撞 | 振荡 | 正式timeout标签 |
|---|---:|---:|---:|---:|---:|
| 远距 | 53 | 15 | 20 | 18（34.0%） | 0 |
| 其余 | 247 | 78 | 137 | 32（13.0%） | 0 |

50个振荡回合均用满600步。代码会把用满预算的失败继续分类为振荡、位姿超差等，因此正式timeout标签与“耗尽执行步数仍失败”的统计含义不同。已行驶后的轨迹源ValueError也会被记为timeout，原因保存在meta.planning_failure。

按同场景比较，增幅主要集中在S1和S6，S2表现相反。

| 场景 | 远距振荡/任务数 | 其余振荡/任务数 |
|---|---:|---:|
| S1_parking_lot | 8/11（72.7%） | 10/44（22.7%） |
| S6_loading_face | 8/11（72.7%） | 5/33（15.2%） |
| S2_diagonal_lot | 2/11（18.2%） | 14/44（31.8%） |

对18个远距振荡回合保存的states_after、goal、tol_pos、tol_yaw独立复算，15个曾进入位置容差，全部回合的位置与航向联合达标步数为0。最终12个位置达标、2个航向达标，条件均按原容差严格小于计算。该组主要表现为接近目标后的联合对齐失败。

## 未确认的问题

- 距离、场景几何、入位方向、接近目标时的运动状态对振荡增幅的各自影响。
- 网络参考质量、Stop Head、MPC跟踪及滚动参考更新的各自贡献。
- 延长执行时间是否带来真实收益，以及GRU是否为具体原因。
- 最新LT44模型的对应闭环比例，其报告中closed_loop_evaluated为false。

以上数字属于LT32模型与协议。距离分组统计尚未建立距离与振荡的因果关系。

## 证据位置

- [LT32 native完整逐回合报告](../../runs/verification/strict-footprint-formal-20261028/results/native/raw-report.json)。
- [LT32保存的逐步状态与控制归档](../../runs/verification/strict-footprint-formal-20261028/results/native/)。18个远距振荡任务索引为22、23、25、27、28、29、30、32、83、85、268、269、271、272、273、275、276、277，对应episode-XXXX.npz。
- [LT32独立复核](../../runs/verification/lt32-independent-review-20261028/report.json)。
- [失败分类实现](../../runtime/engine.py)，`ClosedLoopEngine._build_result`。
- [LT44报告](../../runs/training/lt44-accepted-native-stopping-20261031/fit/report.json)。

2026-11-11调查采用已保存报告与状态数组进行重新统计，未重新运行闭环。后续处理时应保留上述模型、协议和样本身份，以便核对新结论适用范围。
