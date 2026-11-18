# 感知 BEV 空间编码对照（轻量）

## 元数据

- 强度：轻量；状态：实验功能，未授予闭环质量资格。
- 最后更新：2026-11-14。

## 目标

在现有 net-v2 上隔离二维位置编码对纯网络轨迹生成的影响。借鉴 ParkingE2E 的空间对齐思想，本轮只编码 BEV token 的位置，不实现其目标热图、视觉骨干或 Transformer 轨迹解码器。
输入仍为实际感知 BEV、指定目标位姿与车辆状态；GRU、停止头、MPC、任务和判分不改。无新增依赖，不修改旧产物或默认部署。

## 非目标

不在本轮加入历史感知、未知通道、目标热图或新的轨迹输出契约，不宣称完成论文复现或提高泊车成功率。

## 边界与约束

同架构A/B隔离位置编码。模型仍使用现有理想车辆状态与指定目标，历史专家标签允许离线真值；部署禁止用环境真值修补输入或网络参考。正式数据为旧履带契约，不作为轮式网络验收。运行时碰撞真值只作执行后判分。

## 行为与验收

- `SPATIAL-ENC-001`：net-v2 可配置 `spatial_encoding: none | sine_2d`，缺省 none。旧配置/权重与显式 none 前向逐值一致；未知模式拒绝。
- `SPATIAL-ENC-002`：sine_2d 在空间注意力的 key 上增加无可训练参数的二维正余弦编码；query 与 value 保持旧计算。行从前到后，列从右到左，按栅格中心归一化；不读取场景几何、障碍真值或车位边界。支持非方形 BEV；启用时 hidden_dim 必须是4的倍数。
- `SPATIAL-ENC-003`：两模式参数名、参数数量、同seed初值一致，输出仍为局部 (x,y,yaw) 与停止logits；配置随现有checkpoint持久化，跨模式训练恢复/初始化不得静默接受。
- `SPATIAL-AB-001`：配对配置仅 spatial_encoding 与独立输出目录不同；同一感知 train/val、seed、模型规模、训练更新预算、原生停止阈值与MPC。必须使用 image/per_view_v2，无GT目标替换、无运行时回退。该数据仍属履带契约，不提供轮式结论。
- `SPATIAL-AB-002`：短预检核输入身份、有效长度、初始化、真实样本训练/自由推理与checkpoint加载。预检不代表泊车质量；正式训练与完整闭环待用户执行，原生 last.pt 配对，不用val校准部署阈值混淆主要变量。

## 追溯

| ID | 实现与验收入口 | 状态 |
|---|---|---|
| SPATIAL-ENC-001 | model/variants.py；TestSpatialEncoding.test_legacy_none_is_exact_and_position_adds_no_parameters / test_invalid_mode_and_dimension | ✅ 定向聚合63项通过 |
| SPATIAL-ENC-002 | model/spatial_encoding.py；test_cell_centres_and_axis_order / test_only_attention_key_gets_position_and_gradients_flow | ✅ 非方形坐标与梯度验证通过 |
| SPATIAL-ENC-003 | 现有training/checkpoint.py；test_checkpoint_roundtrip_and_cross_mode_initialization_rejected / test_position_model_uses_existing_training_runner | ✅ 旧行为及新配置持久化通过 |
| SPATIAL-AB-001 | 两份net-v2-perception配置；validate_pair；test_pair_configs_only_change_position_and_output；真实预检 | ✅ 配对/感知身份及同seed初值通过 |
| SPATIAL-AB-002 | preflight_spatial_encoding.py；train_spatial_encoding.py；test_training_launcher_checks_overwrite_resume_and_source_drift；人工运行计划 | ⚠️ 软件、两臂20轮及300×2闭环证据完整；到达137→233、碰撞155→62，丢失10旧成功，单seed收益成立但质量/稳定性未获资格 |

实际验证：指定conda环境运行`python -m unittest tests.test_spatial_encoding tests.test_model tests.test_model_variants tests.test_model_registry tests.test_trainer tests.test_training_runner tests.test_training_config tests.test_closed_loop_evaluation`，63项通过（18.343秒）。真实输入预检报告见`runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json`。证据只支持软件可运行，不授予泊车或实时资格。
