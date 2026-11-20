# LT-20261119 · 三轮闭环收益选轨对照

以名义预演版同300的282到达、18碰撞为基线。唯一系统变更为共享选轨加入从当前感知估计的换轨收益及三轮接触风险。网络权重、候选来源、BEV、真实执行MPC、600步上限、10步重规划、seed0和车位容差冻结。训练使用52个独立父任务。原300与训练父任务身份无交集，S9独立留出。

状态为完整300已运行并通过独立复核。阶段产物位于 `runs/verification/portfolio-continuation-{oracle,train,train-enriched,fit-benefit,benefit-screen}-20261119`。短测54项由36到达/18碰撞变45到达/8碰撞/1振荡，出现两次原成功回退。完整300用于衡量净效果和场景退化。核验覆盖同任务身份、冻结摘要、逐项转移、定向筛查的相同任务精确复现、S4与S8碰撞分母、原成功回退和选轨时延。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_continuation_screen runs/verification/portfolio-continuation-benefit-full-20261119 --fit runs/verification/portfolio-continuation-fit-benefit-20261119 --full
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_continuation_screen runs/verification/portfolio-continuation-benefit-full-20261119 --audit --screen runs/verification/portfolio-continuation-benefit-screen-20261119
```

CPU单线程，预计约34分钟。旧同300用时1231秒，54项配对单元耗时约292秒和479秒，按耗时倍率外推约2020秒。已用约1475秒批量数据与评测活动，计入两项回退复盘后累计约1小时。估算受触发频率和难例比例影响。进度由 `progress.json` 提供，逐回合结果保存于 `units/`。退出0且 `report.json` 标记 `completed` 时才视为完成，随后检查 `independent-review.json`。

可用 Ctrl+C 或在输出目录设置 `STOP`。确认进程退出并移除停止标记后，在同一命令加 `--resume`。异常退出残留的 `run.lock` 应先确认PID已退出再移除。所有原基线、训练、筛查产物保留。改变策略时使用新目录。

## 已完成结果

完整执行1490.85秒，按147份冻结输入独立核验300份提交及54个精确复现的短测回合。原282到达、18碰撞对照下，新版282到达、17碰撞、1振荡。11项从碰撞变到达，11项从到达变碰撞，267号从碰撞变振荡。S4碰撞11/50→7/50，S6碰撞4/44→8/44且出现1次振荡，S8仍2/11。短测以外246项原本全部成功，本轮新增9次碰撞，S4三次、S6六次。

选轨P95由227.00毫秒升至798.81毫秒，超过1秒由13次升至41次。结果仅保留为研究证据，原成功保持与分场景门槛未通过。完整复核见 `runs/verification/portfolio-continuation-benefit-full-20261119/independent-review.json`。
