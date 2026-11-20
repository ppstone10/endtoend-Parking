# LT-20261118 · 名义选轨预演的完整配对核验

在已归档的281到达、19碰撞感知重试方案上，独立验证名义选轨预演对选轨延迟和原成功保持的影响。只改变风险头输入的私有MPC预演方式。实际控制仍为原感知重试，场景、车载感知、网络、选轨阈值、每10步重规划及seed0一致。完整评测按相同300任务，保留上一候选的原成功为控制回归条件。筛查时名义预演恢复50、298，53项选轨P95从994降至889毫秒，超过1秒从58降至29次。

```powershell
Set-Location -LiteralPath 'D:\program\endtoend Parking'
& 'D:\conda\envs\endtoend-parking\python.exe' -u -m experiments.portfolio_mpc_handoff runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118 --arm nominal_preview --full
& 'D:\conda\envs\endtoend-parking\python.exe' -m experiments.portfolio_mpc_handoff runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118 --audit --screen runs/verification/portfolio-mpc-handoff-nominal-preview-screen-20261118
```

之前同300用时1343秒，本臂私有预演减少扩展搜索，CPU单线程预计22～28分钟，实际随候选触发次数变化。冻结的原结果和53项产物保留。运行回合提交保存在 `units/`，用 `progress.json` 查看分母，退出0且 `report.json` 标为 `completed` 即运行完成。用上面的核验命令检查任务身份、冻结摘要、逐回合结果、53项结果复现、分场景及耗时。回看所有新增失败，比较超过1秒的比例和绝对次数。

需要停止时使用 Ctrl+C 或设置输出根目录的 `STOP`。确认进程退出并移除停止标记之后加 `--resume` 恢复。异常退出残留锁需核实其中PID已结束方可移除。提交复核时提供输出目录、`report.json`、`independent-review.json`。重新试验不同策略使用新目录。

## 已完成

完整300于1231.22秒结束，独立复核通过139份冻结输入、300个单元和53项筛查精确复现。名义预演为282到达、18碰撞、0其他失败，恢复50与298，新增34号碰撞。选轨P95从235.14降到227.00毫秒，P99从1064.21降到838.10毫秒，超过1秒从94次降到13次，单次最大由1514.97升至1959.32毫秒。原成功保持条件未通过，保留为实验候选。结果见上述输出目录。
