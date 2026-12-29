# EONPost

面向 EONSim 的三维流场后处理工具。读入求解器的流体快照，在本地完成涡结构诊断、跨拍统计、POD、SPOD 和动态模态分解（DMD），输出可旋转的离线报告、CSV、NumPy 数组与 VTK 场。支持固定网格和保持节点对应关系的 ALE 动网格。所有物理输入均用 SI 单位。

**技术选型**　VTK 负责非结构网格读写、插值、剖切和流线。PyVista 提供 Python 过滤器和三维窗口。EONPost 负责分片所有权、流固域筛选、单元积分、统计与模态分析。批处理不需要启动图形界面、PETSc 或 ParaView。

[方法与文献](docs/methods.md) · [验证与复现](docs/validation.md) · [网格收敛](docs/taylor-green.md) · [DMD 对照实验](docs/dmd.md) · [Mac 桌面版](macOS/README.md)

## 安装

建议在独立的 Python 3.12 环境中运行。可使用 pip 或 uv。

```bash
git clone https://github.com/saitoasukakawaii/EONPost.git
cd EONPost
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
eonpost --help
```

Windows 下可使用 `.venv\Scripts\python.exe -m eonpost`。已安装包之后也可从任意目录调用 `python -m eonpost`。

macOS 14 及以上、安装 Swift 6 后可运行 `bash macOS/build.sh build/desktop`，随后打开 `build/desktop/EONPost.app`。图形版内置弯管样例，支持选择数据、预览、设置分析参数和保存结果。默认构建依赖上述 Python 环境，另有[包含 Python 和 VTK 的独立构建](macOS/README.md#本机独立包)。

## 直接试用

```bash
eonpost demo -o out/demo
```

打开 `out/demo/analysis/report.html`。输入数据由本地脚本生成，包含一段弯管中的轴向脉动、螺旋运动和交替偏流。整段去均值后应有 3 个速度模态，按相位去均值后仅有 1 个。主频为 1.25 Hz。这是有已知答案的后处理测试场，未求解流体方程。

在“波动与湍流”中切换速度 RMS、雷诺剪切应力、各向异性或压力波动。从 4 拍起，报告会同时列出前后等长时窗各自的残差能。下方曲线可固定首拍或末拍，查看[改变统计时窗的影响](docs/validation.md#跨拍统计的时窗敏感性)。在 POD 或 DMD 页选择“单模态速度”可逐帧播放该阶对速度的贡献。

![弯管样例的 POD 模态、能量占比和时间系数](docs/bend.png)

在“POD 检验”页比较前 3 拍训练误差和末拍投影误差。在“固定探针”页切换管心与偏心位置，比较同一坐标的速度、压力和 Welch 谱。详见[固定探针与采样覆盖率](docs/probes.md)。

用同一份输入复核跨拍残差和速度重构。

```bash
eonpost analyze out/demo/input/bend/bend.pvd -o out/residual \
  --period 0.8 --center phase --modes 3 --spod 48 --reconstruct --verify
eonpost verify out/residual --against out/demo/input/bend/bend.pvd
```

可另用 `eonpost benchmark -o out/tgv` 运行 [Taylor–Green 衰减涡](docs/taylor-green.md)。这个算例有解析速度、压力、涡量、Q 和 DMD 衰减率，能区分网格误差与模态截断误差。

## 分析已有流场

```bash
eonpost inspect case/elastic.pvd --all
eonpost analyze case/elastic.pvd -o out/arch --modes 6 --studio --progress
```

打开 `out/arch/report.html` 即可查看物理场、剖面、流线、波动能、模态占比与时间系数。HTML 无需联网。浏览器内可拖动旋转、滚轮缩放、悬停读数、切换物理量和导出曲线。`studio/result.eonview` 可由 EONStudio 打开。每次运行使用新的或空的输出目录。

若已有求解器 JSON 或 `eon.anatomical-case.v1` 清单，可直接查找已生成的流体文件。程序只读取数据。发现多套输出时，请明确选择索引。普通 `analyze` 只使用显式给出的物性等选项。`--use-case` 用匹配的配置补齐缺省物性、可用周期、区域映射和壁面文件，显式选项优先。建议的 SPOD 窗长仍需用 `--spod` 指定。

```bash
eonpost inspect case/anatomy.eoncase --suggest
eonpost analyze case/anatomy.eoncase --use-case --studio -o out/with-config
```

下例对应一组合成弓部算例，周期 0.8 s，输出间隔 0.02 s，五拍共 200 帧。使用第 2 至 5 拍做相位统计，末拍做壁面统计。请按自己的数据设置时间、密度和动力黏度。

```bash
eonpost analyze case/elastic.pvd -o out/cycles \
  --start 0.82 --end 4 --period 0.8 --density 1060 --viscosity 0.0035 \
  --vascular-map case/vascular.map --wall-faces case/elastic_wall_rank*.csv \
  --wall-start 3.2 --phase-fields --budget --modes 6 --spod 80 \
  --reconstruct --studio --progress
```

- `--period` 用于严格匹配每拍的相位网格，至少需要两个完整周期。相位数由实际时间戳决定。开始与终止时刻重复同一相位时，统计剔除末端的重复样本，区间积分保留末帧。
- `--center time` 为默认的去时间均值 POD 和 SPOD。`--center phase` 分析跨拍残差，需指定周期。`--modes 0` 关闭普通 POD。可独立使用 `--modes 0 --spod 80`，避免形成全时域 POD 相关矩阵。
- `--pod-holdout-cycles 1` 另用前段训练基底、留出末拍检验。无周期时可改用 `--pod-holdout-frames 20`。在报告的“POD 检验”对比训练与留出投影误差、查看节点误差图。参见[方法、文件和八组对照](docs/pod-holdout.md)。
- `--spod 80` 使用 80 点周期 Hann 窗、半窗重叠，必须等时间间隔且至少两段。`--frequency` 指定导出模态的目标频率，默认选非零频率中第一阶功率最大的频点。
- `--dmd 12` 在等间隔数据上运行精确 DMD，源快照秩上限为 12。默认原始速度，`--dmd-center time` 和 `--dmd-center phase` 分别去除整段和相位均值。`--dmd-delays 4` 用相邻四帧构造一个延迟状态。DMD 系数没有正交能量占比的含义，需检查单步与全时窗误差。
- `--series` 另存逐帧派生场。`--probe X Y Z` 可重复，采样固定空间位置，域外值留空。`--no-report` 适合仅需机器读取结果的批任务。单帧输入只计算瞬时量。
- `--wall-faces` 从 CSV 读取 `node_a,node_b,node_c,region`。壁面剪切全部通过原始速度场重算。面文件要覆盖目标壁面，避免混入入口、出口。第一次观测前的剪切历史不可恢复。
- `--verify` 在发布前读回原始快照和导出量，失败则不保留残缺结果。结果写入 `summary.json` 中的 `verification` 及报告的“计算说明”。事后可随时用 `eonpost verify 结果目录` 做[只读复核](docs/validation.md#对自己的分析结果做复核)，指定 `--against 原始索引` 再核对原始输入。

## 文件与物理含义

分析目录的数值文件均使用 SI 单位。参考域最长边小于 1 m 时，报告将长度、体积、流量、动能和功率换算成 mm、mL、mL/s、mJ 和 mW。报告内单独下载的曲线 CSV 使用图上的单位，列名注明单位。

| 文件 | 内容 |
|---|---|
| `summary.json`、`history.csv` | 分析配置、版本、节点统计、时间窗口、体积、动能、压力、散度、螺旋度和可用时的黏性耗散 |
| `instantaneous.vtu`、`flow/flow.pvd` | 当前坐标上的末帧及可选全序列。单元场包括速度梯度、涡量、应变率、Q、λ₂、λci 等 |
| `analysis.vtu`、`energy.csv` | 参考构形上的均值、速度协方差、各向异性、RMS、波动能、强度、可选相位分解与参考域生产和耗散 |
| `cycles.csv`、`phases.csv` | 前 n 拍和后 n 拍的残差能、相位均值变化、相邻拍速度差、逐相位能量及等长前后窗对照 |
| `phase/phase.pvd` | 各相位的均值和残差统计。时间戳为相对第一帧的相位偏移 |
| `pod_energy.csv`、`pod_coefficients.csv`、`pod.npz` | 通过数值秩检验的特征值、占比、保留模态、系数和权重。按相位中心化时另存 `phase_mean.npy` |
| `spod.csv`、`coefficient_psd.csv` | 各频点谱能量和 POD 系数单边功率谱。指定频点的 SPOD 实部、虚部和模幅保存在 `analysis.vtu` |
| `dmd.csv`、`dmd.npz` | 复特征值、有符号频率、增长率、拟合系数与复模态。保留共轭对，另在 `analysis.vtu` 输出实部、虚部与模幅 |
| `reconstruction/reconstruction.pvd` | 各实际网格上的原始速度、截断重构与误差 |
| `regions.csv`、`sections.csv`、`probes.csv` | 按 V/S 映射划分的区域、定向截面空间及相对通量、几何扫掠量与可选探针 |
| `probe_statistics.csv`、`probe_spectra.csv` | 固定坐标的有效覆盖率、速度与压力波动，`--probe-welch L` 另存分段长度为 L 的单边谱 |
| `pod_training.npz`、`pod_training_mean.npy`、`pod_holdout*.csv` | 前段训练的独立基底与均值，逐阶及逐帧检验结果 |
| `wall.vtp`、`wall.csv` | 末帧壁面切向牵引、TAWSS、OSI、RRT、参考面积和有效性标记 |

`eonpost view out/arch/analysis.vtu --field total_k_m2_s2 --slice y` 可打开 PyVista 切面窗口。带有图形上下文的系统可追加 `--screenshot view.png`。灰色表示该量无定义。VTK 文件也可在 ParaView 中加载，需同时使用该量的有效性标记。

```bash
eonpost extract out/arch/instantaneous.vtu slice --origin -0.038 0 0 --normal 0 0 1 -o out/inlet
eonpost extract out/arch/instantaneous.vtu line --origin -0.048 0 0.01 --end -0.028 0 0.01 -o out/profile
eonpost extract out/arch/instantaneous.vtu streamlines --seed -0.038 0 0.001 -o out/paths
```

剖面积分的正向与输入法向一致，默认取离给定点最近的连通截面。`--all-components` 合并平面上所有分量。另有 `clip`、`contour`、`threshold`。瞬时流线与随时间积分的粒子轨迹有不同含义。

## 适用边界

- 处理单一流体域的 VTU、PVTU、PVD 和 EON Tet4 XDMF/HDF5。VTK 体单元支持 Tet4、Hex8、Prism6、Pyramid5。V/S、逐壁面剪切和参考域波动预算限 Tet4。索引引用同目录文件。仅打开可信数据。
- 默认速度为节点三分量 `velocity`，压力 `pressure` 可缺省。EON 已把位移加入物理坐标。通过 `X = x − mesh_displacement` 恢复参考构形。节点、单元与区域必须可一一对应。没有实现重网格投影或分布式计算。
- 脉动流的整段波动包含周期性运动。跨拍残差还可能含启动漂移、非周期运动和数值误差。该模块只统计已解析的速度场，无法从快照推断未解析的湍动。合成算例用于软件验证，不用于临床决策。
- 快照法使用一致质量矩阵与归一化时间权重。POD 最优性针对选定的参考体积内积。空间模态的符号不唯一，重根应比较子空间。`--tile-mb` 控制空间分块目标，时间相关矩阵仍占 O(T²) 存储。

实现依据包括 [VTK XML 规范](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html)、[Sirovich 的快照法](https://doi.org/10.1090/qam/910462)、[流动模态分析综述](https://arxiv.org/abs/1702.01453)、[Jeong 与 Hussain 的涡判据](https://doi.org/10.1017/S0022112095000462)、[SPOD 实践指南](https://doi.org/10.2514/1.J058809)及[主动脉跨心拍统计研究](https://doi.org/10.3389/fbioe.2022.836611)。
