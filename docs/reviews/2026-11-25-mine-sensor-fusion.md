# 矿区点云与图像融合研究

建议以**标定三维投影、点级语义、车辆尺度可通行 BEV**为首选路线。先用真实露天矿区样本校验时间同步与投影，再固定 LiDAR 几何分支，测量图像语义对危险区域检出和泊车规划的增益。本轮完成公开实现调研和道路实测单帧几何对照。AutoMine-Nav 原始成对帧尚未取得，矿区效果与路径收益待验证。

## 项目当前方法

- `LiDAR2BEV` 把点转到车体局部坐标，裁剪 ROI、随机降采样、按固定高度滤地，再栅格化成占据、最大高度和密度。空栅格没有区分自由与未观测。坡面、路肩和坑边需要另做地面与可通行性评估。见 `sensor2bev/lidar_bev.py`。
- `Camera2BEV` 对每台相机按内参、安装高度、俯仰和偏航做平面逆透视映射，取亮度阈值得到 `target`，多视角落入同一栅格时取最大值。模拟图像主要是由环境车位真值渲染出来的高亮形状。直接对真实 RGB 套阈值会把车体反光和亮色地面一起当成候选目标。见 `sim/sensor_camera.py`、`sensor2bev/camera_bev.py`。
- `BEVFusion` 对齐网格后拼接两路并追加自车轮廓，得到 `occupancy, height, density, target, vehicle`。当前共享神经规划器要求 `target` 使用 `per_view_v2`，并结合目标位姿和车辆状态输出候选轨迹及停止预测。见 `sensor2bev/fusion.py`、`model/shared_planner.py`。

## 可借鉴的公开方法

| 来源 | 公开做法 | 对本项目的用法 |
| --- | --- | --- |
| [nuTonomy / Aptiv PointPainting](https://openaccess.thecvf.com/content_CVPR_2020/papers/Vora_PointPainting_Sequential_Fusion_for_3D_Object_Detection_CVPR_2020_paper.pdf)、[Autoware 投影融合实现](https://autowarefoundation.github.io/autoware_universe/latest/perception/autoware_image_projection_based_fusion/) | 用内外参将点云投到图像，读取分割类别分数。Autoware 也公开了接收 2D 检测 ROI 的版本。 | 首选低成本对照。保留每格点数和相机覆盖，追溯前景遮挡及缺测。项目原型实现投影和概率栅格化，可输入外部概率图，语义模型训练与推理留待矿区数据。 |
| [百度研究 / 马里兰大学 TNS](https://arxiv.org/abs/2109.06250) | 面向实地挖掘机，把图像地形分类和 LiDAR 地形几何综合成可通行图，再供规划与控制使用。 | 与矿区任务最接近。优先验证碎石、积水、坑边、坡度和地表粗糙度如何影响不同车型的通行代价。论文工地结果仅供方案参考。 |
| [MIT BEVFusion](https://github.com/mit-han-lab/bevfusion)、[Autoware TensorRT 实现](https://autowarefoundation.github.io/autoware_universe/latest/perception/autoware_bevfusion/) | 图像和点云分别编码到共享 BEV，再融合特征做检测或地图分割。 | 当点级融合因稀疏点支持而丢失关键区域时，再用同一留出集对照。MIT 原版 Apache-2.0，公布环境为 Python 3.8、PyTorch 1.9–1.10.2；本仓库固定 Python 3.12。Autoware 节点的现成模型面向 3D 检测。 |

## 已跑通的实测对照

样本为 OpenMMLab 的 KITTI 000008 预处理道路样例，标定来自 KITTI 官方检测训练包。明确用 1.73 m 作为点云局部地面基准近似值，平面位移和高度阈值结果依赖该假设。深度筛选容差 0.20 m，网格为 40×40 m、0.25 m/格。[OpenMMLab 样本](https://github.com/open-mmlab/mmdetection3d/tree/main/demo/data/kitti) · [KITTI 官方检测数据](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)

| 诊断项 | KITTI 000008 |
| --- | ---: |
| 输入点数 / 三维投影落图点数 | 17,238 / 17,238 |
| 像素深度筛选后点数 / 其中落在 BEV 范围内 | 17,144 / 14,638 |
| 相机有支持的 BEV 栅格 | 1,527 |
| LiDAR 占据格 / 同时有相机支持 | 1,127 / 1,125 |
| 三维与零高程投影共同落图的点数 | 13,955 |
| 两种位置的像素位移中位数 / P95 | 48.3 / 156.9 px |

输入是预处理后的单前视域样例，落图比例无法外推到 360° 原始扫描。投影叠加图中可以观察车身、路面和两侧边界的投影形态。像素位移衡量该帧对零高程假设的敏感度，未提供独立点像对应与原始时间戳，因此真实重投影误差和时间偏差未知。按像素最浅点约束只能排除同像素投影的远端候选，对相邻像素遮挡和未被激光击中的遮挡物仍需进一步验证。

在仓库根目录复现，输出需使用新目录。现有样本目录包含 OpenMMLab 下载的 `000008.bin`、`000008.png` 和 [KITTI 官方标定包](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip)。

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' scripts/study_mine_sensor_fusion.py `
  --kitti-example data/fusion-study/kitti-000008 --lidar-height 1.73 `
  --output runs/diagnostics/mine-fusion-kitti-replay
```

## 矿区数据接入和评价

第一批用 [AutoMine-Nav SUV_01 1K](https://github.com/DeSCI-aca/AutoMine-Nav) 检查露天矿区的几何对齐。官方入口提供同步 Ouster 点云、双目和标定信息，当前可访问外参和网盘提取页，原始帧未下载。读取原始序列后先核查图像畸变模型、内参、帧名及官方时间戳、变换方向和车辆原点。避免仅按文件顺序配对，有运动与逐点采样时间时先去畸变，再统一到图像参考时刻。AutoMine 检测数据可补充矿车、工程机械等障碍标注，其可用性需通过数据方确认。目标泊车区、结束姿态、可执行专家轨迹、可通行区域和独立碰撞真值需核实覆盖，缺失时在目标矿区独立补采补标。[AutoMine 检测论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Li_AutoMine_An_Unmanned_Mine_Dataset_CVPR_2022_paper.pdf) · [AutoMine 官方下载说明](https://automine.cc/download/)

通用命令接受一帧 NPZ，并以 `--source` 记录数据集、序列和帧身份。

```powershell
& 'D:\conda\envs\endtoend-parking\python.exe' scripts/study_mine_sensor_fusion.py `
  --frame data/fusion-study/mine-frame.npz --source '数据集/序列/帧号' `
  --output runs/diagnostics/mine-fusion-frame
```

`mine-frame.npz` 字段如下。车体系 X 前、Y 左、Z 上，米制，局部地面基准设为 Z=0。光学系 X 右、Y 下、Z 前。

| 字段 | 数据 |
| --- | --- |
| `points` | `N×4`，xyz 和 intensity |
| `rgb` | 校正后的 `H×W×3`，`uint8` RGB |
| `intrinsics`, `camera_from_ego` | 校正图像的 `3×3` 内参、车体到相机光学系的 `4×4` 刚体变换 |
| `lidar_seconds`, `camera_seconds` | 成对提供同一时基下的秒级时间戳，允许成对缺省。默认阈值 50 ms，可基于实际车速、转速和像素容差另行设定 |
| `semantic_probabilities`, `semantic_classes` | 可选，成对提供 `H×W×K` 的 `[0,1]` 概率和按通道排序的 `K` 个 Unicode 类名。概率图必须与校正后图像对齐 |
| `reference_indices`, `reference_uv` | 可选，成对提供 `M` 个独立标注的点云行索引和 `M×2` 的 `(u,v)` 对应像素。标注需独立于待测投影 |

每次输出 `report.json`、`projection_overlay.png`、`fused_bev.png` 和 `fusion.npz`。张量包括 LiDAR 三通道、归一化 RGB、布尔相机支持和相机支持点数，可选语义概率，另保留可见点索引、像素和深度。空值格以掩码区分，LiDAR 空格仍需用独立的自由空间观测建模。网格和方向沿用 `BEVConfig`，预览以车前向上、车左在图左展示。

正式比较固定样本切分、车型、栅格、目标、规划器、执行器和评估真值，仅改变传入的感知表示。以完整采集序列和矿区划分留出集，避免相邻帧同时进入训练和评估。

1. **对齐**。将清晰地面边缘、道路边界、车辆边缘的独立 3D–2D 对应点分近、中、远距离统计重投影 P50/P95 及落图分母。增加时间和外参受控偏移，检查动态车辆边缘、粉尘和遮挡。平面分支使用相同标定与同一语义图，只改变地面假设，另报告该分支出界的样本。
2. **感知**。同一留出集比较 LiDAR-only、平面投影语义、三维点级语义。独立评估障碍召回、可通行 IoU、障碍错判为可通行的比例、未知覆盖；按粉尘、逆光、斜坡、路肩/坑边、近距遮挡和相机缺失分层，给出各组分母与处理耗时 P50/P95。坡地上用地面相对高度、局部坡度与粗糙度补充固定 `ground_z` 对照。可参考 [STONE 车辆轨迹辅助可通行标注](https://konyul.github.io/STONE-dataset/)，并用独立标签核验矿卡尺度下的可通行性。
3. **规划**。保留当前目标位姿输入、候选轨迹和停止头，以新方案版本训练 BEV 输入编码器，将占据、可通行代价、语义与观测掩码接到相同栅格。先用矿区真值和同一专家、模型训练预算做离线对照，再做回放/闭环。主指标为严格达位并停稳率、碰撞率、最小车体扫掠净空和过度停车，同时记录动态场景的干预和推理延迟。使用同一外廓和控制门禁检查模型输出，独立评价碰撞与净空。现有权重依赖 `target` 的原语义，融合研究张量需要专门的输入层与训练。

行为追溯见 [MINE-FUS](../../spec/mine_sensor_fusion_study.md)。
