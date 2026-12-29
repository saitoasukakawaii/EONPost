# 复核 EONPost

## 无求解器的公开测试

在项目根目录完成 [安装](../README.md#安装) 后运行以下命令。样例输入、输出和临时缓存不入库。

```bash
python -m pytest -q
ruff check eonpost tests scripts macOS
ruff format --check eonpost tests scripts macOS
node --check eonpost/report.js
eonpost demo -o out/demo
eonpost analyze out/demo/input/bend/bend.pvd -o out/residual \
  --period .8 --center phase --spod 48 --modes 3 --reconstruct
```

Node 仅用于前端语法检查。弯管样例包含 1,225 个节点、5,184 个四面体和 4 个周期。每周期 24 个相位，含终点共 97 帧，统计使用 96 帧。三种空间分布分别乘以独立的时间信号。其中两项每拍相同，另一项隔拍换号。由此独立预知去均值后的秩为 3，跨拍残差的秩为 1。

在 Apple Silicon、Python 3.12、NumPy 2.5.5、SciPy 1.18.1、VTK 9.7.3、PyVista 0.49.3 下，默认算例第一模态占比为 96.7605%，3 阶相对重构误差为 8.11×10⁻¹⁶，质量正交误差为 1.11×10⁻¹⁵，SPOD 选中 1.25 Hz。不同线性代数库的末位舍入、模态符号和简并子空间基可能不同。

| 检查对象 | 与实现独立的参照 |
|---|---|
| [体单元与涡判据](../tests/test_flow.py) | 仿射速度、刚体旋转、压缩、解析几何和积分 |
| [Taylor–Green 衰减涡](taylor-green.md) | 从解析解写出 VTU，比较五级空间分辨率的插值、梯度、能量及谱模态 |
| [输入](../tests/test_io.py) | 两个 MPI 分片与共享节点、乱序和不活跃点、meshio 回读、按 EON 数据集约定构造的 XDMF/HDF5 |
| [统计量](../tests/test_statistics.py) | 非等间隔梯形权重、各向同性和单分量、跨拍零残差、线性剪切的生产与耗散 |
| [模态](../tests/test_modal.py) | 直接加权 SVD、复 SVD、奇偶采样窗、Parseval、截断与零方差 |
| [DMD](../tests/test_dmd.py) | 已知增长率的旋转、共轭对、同一空间方向的延迟状态、质量加权与全时窗拟合 |
| [壁面和截面](../tests/test_vascular.py) | 解析移动面、坐标旋转、非整帧起点、反向与零剪切、故意错误的外部剪切列 |
| [VTK 查询](../tests/test_query.py) | 法向反转、恰在边界的平面、多连通面、探针越界与结果回读 |
| [工作流](../tests/test_workflow.py) | CLI 端到端重构、NPZ 和 VTK 逐点对照、报告转义、无压力单帧、异常回滚和输出保护 |
| [结果复核](../tests/test_verify.py) | 修改原始帧、表格、复模态系数及压缩文件，要求诊断失败并避免发布半成品 |

## 对自己的分析结果做复核

`demo` 以及带 `--verify` 的 `analyze` 在结果写入临时目录、报告生成前读回一次原始流场与导出量。任何不一致都会中止作业。已有结果也可以在不改动文件的情况下重新检查。

```bash
eonpost verify out/demo/analysis
eonpost verify out/demo/analysis --against out/demo/input/bend/bend.pvd
```

第一条核对导出文件之间的一致性。如果保存了 `flow` 或 `reconstruction`，也会用其中的速度和压力做复算。第二条从明确选择的输入重新取出分析时窗，以输出中的物理选项、时间戳和节点号对齐。返回的 JSON 中 `comparison` 区分 `exports only`、`flow`、`reconstruction` 和 `input`。校验失败时命令行返回 2，诊断写入标准错误。

- 检查时间、网格、压力与速度的方差分解、协方差半正定性、湍流强度与各向异性掩码、壁面有效面积及均值。存在逐相位场时，从这些场恢复整体统计。
- 对照 PVD 时刻和各导出 VTU 的 `TimeValue`，检验速度模、重构残差模及各项 RMS 的非负性。从雷诺协方差的特征值重算各向异性三分量权重，即使三个数仍在 [0, 1] 内且和为 1，也能发现错误的分量组合。
- 从 NPZ、VTK 和 CSV 复算 POD 投影系数的加权协方差与截断能量，验证 POD 和 SPOD 的空间正交性。比较 SPOD 频谱积分与逐窗时域能量。逐值核对 DMD 复模态、系数递推、增长率和频率。DMD 只要求单模态归一化。
- 对照累计能量占比、导出标志、所选频点、模态幅值与 DMD 系数 RMS。另用逐窗实数 FFT 独立检查每阶 POD 时间系数的 Welch 单边谱，返回已核对的 `welch_spectra` 数量。
- 读回速度时逐帧累计速度均值偏差、协方差和压力方差，从模态及系数重构并积分误差。对四面体用体积三重积和重心坐标的解析二阶矩，独立检查瞬时动能、体积和均压。即使选择集总质量，瞬时动能仍按一致积分复核。

复核从磁盘读取整个选中时窗，需额外的读取时间和模态内存。它检查数值恒等式与跨文件传递，并不保证原始场正确或网格已经收敛。截面扫掠量、区域积分和各壁面与原求解器逐项比对的方法见下文。

### 在 macOS 上验收报告与 EONStudio

```bash
mkdir -p build
swiftc -swift-version 6 -parse-as-library -target "$(uname -m)-apple-macos14.0" \
  tests/ReportCheck.swift -o build/check-report
build/check-report out/demo/analysis/report.html build/desktop 1280 1180
build/check-report out/demo/analysis/report.html build/mobile 390 844
```

仅在自己生成的报告上运行此检查。它在不持久化数据的 WKWebView 内依次切换可用页签、物理量、几何显示和模态，检查 JavaScript 错误与页面溢出，导出各页截图以供复核。另有 EONStudio 源码时，可与其实际读取器共同编译下列探针。EONStudio 接口为 v1 单场静态视图。半剖面按单元中心选取完整单元，避免引入文件格式不支持的新节点。实体剖切请用 `extract slice`。

```bash
swiftc -swift-version 6 -parse-as-library -target "$(uname -m)-apple-macos14.0" \
  ../EONStudio/macOS/Sources/Dataset.swift tests/StudioCheck.swift -o build/check-studio
build/check-studio out/demo/analysis/studio
```

## 与 EONSim 求解器逐项比较

以下是另两组本地合成流固算例的审查结果，原始求解文件不随仓库发布。它们检验后处理对原始离散场的解释，不用于论证物理收敛或临床有效性。

| 设置 | 三分支弓部 | 双腔模型 |
|---|---:|---:|
| 选中时窗 | 0.82–4.00 s | 0.84–4.00 s |
| 间隔与帧数 | 0.02 s × 160 帧 | 0.04 s × 80 帧 |
| 活跃流体节点 / 文件节点 | 1,475 / 4,221 | 672 / 1,120 |
| 四面体 | 5,568 | 2,388 |
| 区域时刻 / 截面时刻 / 壁面数 | 960 / 1,280 / 1,760 | 320 / 2,560 / 832 |
| 时序和壁面核对值数 | 43,344 | 35,136 |
| 区域体积最大绝对差，m³ | 3.12×10⁻¹⁹ | 8.05×10⁻²¹ |
| 区域均压最大绝对差，Pa | 1.11×10⁻¹⁰ | 6.25×10⁻¹³ |
| 绝对螺旋度积分最大绝对差，m⁴/s² | 2.12×10⁻²⁰ | 3.31×10⁻²³ |
| 截面相对流量最大绝对差，m³/s | 2.03×10⁻²⁰ | 4.24×10⁻²² |
| 扫掠体积最大绝对差，m³ | 2.07×10⁻²⁵ | 3.23×10⁻²⁷ |
| TAWSS 最大绝对差，Pa | 6.94×10⁻¹⁷ | 1.73×10⁻¹⁷ |
| OSI 最大绝对差 | 3.89×10⁻¹⁶ | 5.55×10⁻¹⁶ |
| RRT 最大绝对差，Pa⁻¹ | 0.0134 | 25.9 |
| RRT 最大相对差 | 5.80×10⁻¹² | 2.67×10⁻¹⁰ |

两组都使用周期 0.8 s、密度 1060 kg/m³、动力黏度 0.0035 Pa·s，壁面统计为 3.2 至 4.0 s。比较脚本按时间及物理编号匹配，壁面只用三个节点编号定位。同一时间须有完整的区域、截面和壁面集合。首帧前一个区间的端点不在选中时窗内，因此首帧相对流量和扫掠量留空，后续要求连续的求解器输出。RRT 涉及极小净剪切的倒数，应同时查看两种误差。核对中最大误差与容差的比值约 0.0268。具体每列容差见 [verify_native.py](../scripts/verify_native.py)。

```bash
# 先按 README 的四拍命令生成 out/cycles。参数是文件名前缀，不含 .pvd。
python scripts/verify_native.py case/elastic out/cycles > out/checks.json
```

弓部的时间中心化 POD 首阶占 97.9009%，6 阶保留 99.9927%，相对速度波动重构误差为 0.85454%。80 帧窗、40 帧重叠得到 3 个分段，SPOD 主频为 1.25 Hz。相邻拍间速度差 RMS 从 1.342 降至 0.416、0.122 mm/s。跨拍残差占整段波动能约 0.0319%，其中仍包含启动效应。不能据此断言已达到湍流统计稳定。

### 跨拍统计的时窗敏感性

以各自选中时窗的第一拍为第 1 拍。逐一截取下表的原始物理时间段，用每段自己的相位均值独立计算。比较所得参考体积平均跨拍残差能，单位为 m²/s²。固定首拍、固定末拍以及相邻拍差值公式共覆盖了全部 12 个结果，与独立重算的最大相对差为 6.67×10⁻¹⁶。

| 拍号 | 三分支弓部 | 双腔模型 |
|---|---:|---:|
| 1–2 | 2.25015×10⁻⁷ | 4.54474×10⁻¹² |
| 2–3 | 2.16429×10⁻⁸ | 9.44853×10⁻¹⁵ |
| 3–4 | 1.87529×10⁻⁹ | 2.70274×10⁻¹⁷ |
| 1–3 | 2.74037×10⁻⁷ | 4.22566×10⁻¹² |
| 2–4 | 2.63327×10⁻⁸ | 8.84727×10⁻¹⁵ |
| 1–4 | 2.67079×10⁻⁷ | 3.62277×10⁻¹² |

弓部前两拍和后两拍的总波动能分别约为 8.3673×10⁻⁴ 和 8.3625×10⁻⁴ m²/s²，相差不足 0.06%。同样两段的跨拍残差能相差约 120 倍。只检查总波动能容易忽略尚在衰减的启动分量。双腔末两拍残差极小，应优先看绝对量。每段只有两次同相位观测，不能据此判断真实湍流水平或统计稳定性。

```bash
eonpost analyze case/elastic.pvd --period .8 --start .82 --end 2.4 \
  --center phase --modes 4 --verify -o out/early
eonpost analyze case/elastic.pvd --period .8 --start 2.42 --end 4 \
  --center phase --modes 4 --verify -o out/late
```

## 并行 I/O 与 ParaView

另外以同一小型流固模型实跑 6 步 EONSim。串行二进制 VTU、两进程 ASCII PVTU、两进程并行 HDF5 分别记录 655、692、655 条节点数据，经流体域筛选都得到 270 个活跃点和 696 个四面体。两套双进程结果的全部坐标、速度和压力逐值相等。串行相对双进程的最大绝对差依次为 1.39×10⁻¹⁷ m、2.68×10⁻¹⁵ m/s 和 6.82×10⁻¹³ Pa。以 0.053 s 为壁面起点对 HDF5 的输出和求解器日志另行比较，涉及 36 条区域、48 条截面和 440 条壁面记录，共 7,220 项数值与标志。

```bash
python scripts/compare_series.py case/parallel.pvd case/hdf.series.xdmf --exact
python scripts/compare_series.py case/serial.pvd case/parallel.pvd
```

安装了 ParaView 后，可用随附的 `pvpython` 载入结果，调用其 [Integrate Variables 滤镜](https://www.paraview.org/paraview-docs/latest/python/paraview.simple.__init__.IntegrateVariables.html) 独立检查几何体积、均压和若干场积分。此项检查限制为 Tet4。对单元派生值的积分验证的是文件传递和积分过程，原始梯度另有解析测试。ParaView 6.2.1 读入弯管、弓部、双腔与 6 步 HDF5 案例转换结果，末帧体积及均压最大绝对差分别为 1.49×10⁻¹⁹ m³ 和 3.64×10⁻¹² Pa。

```bash
pvpython --disable-registry scripts/verify_paraview.py out/demo/analysis
```

若启用了 `--series`，脚本还会在取样口径相同时运行 [Temporal Statistics](https://www.paraview.org/paraview-docs/latest/python/paraview.simple.html#paraview.simple.TemporalStatistics)。先检查时刻和每个输出位置的节点编号，随后逐节点比较三分量平均速度、三分量 RMS、由标准差计算的总波动能，以及可用的均压和压力 RMS。ParaView 默认给各帧等权。若 `flow.pvd` 比统计序列多一个重复相位端点，或 `energy.csv` 的权重不等，`temporal.status` 会记录为 `skipped` 并标明理由，其他积分检查照常执行。没有输出完整时序时不执行此项检查。

在上述弓部、双腔算例上共核对 19,323 个标量值。两者合计的最大绝对差如下。此项对照独立于与求解器日志的 85,700 项比较。沿 ALE 的同一节点做统计，不能把结果解释为固定空间点的时间统计。

| 节点量 | 两组数据中的最大绝对差 |
|---|---:|
| 速度均值，m/s | 8.33×10⁻¹⁷ |
| 速度 RMS，m/s | 5.55×10⁻¹⁷ |
| 总波动能，m²/s² | 5.21×10⁻¹⁸ |
| 平均压力，Pa | 1.10×10⁻¹¹ |
| 压力 RMS，Pa | 1.09×10⁻¹² |

```bash
eonpost analyze case/elastic.pvd --start .82 --end 4 --period .8 \
  --series --verify -o out/check-arch
pvpython --disable-registry scripts/verify_paraview.py out/check-arch
```

对于同时启用 `--series` 和 `--probe` 的多帧四面体算例，脚本用 ParaView 逐帧读取当前网格，筛选包围盒，再直接求解重心坐标。它不调用 EONPost 的定位器。弓部、双腔、并行 HDF5 分别核对 320、160、6 条观测，三分量速度、速度模和压力合计 2,430 个值。速度最大绝对差为 5.55×10⁻¹⁷ m/s，压力为 1.82×10⁻¹² Pa。改变副本中的单个压力值后，脚本定位到相应探针和时刻。

### 审查中固定下来的回归条件

1. 流固联合输出中只使用流体单元实际引用的节点。当前坐标已含位移，瞬时体积和壁面计算不重复加位移。
2. VTK 可能遗漏恰与平面重合的入口面。核对外表面的共面三角形并补入缺失部分，以指定法向积分。测试覆盖同一平面穿过一个管段、同时贴合另两个相反朝向入口的情形，内部共面不重复计入。
3. 微弱 SPOD 频率在先形成时间相关矩阵再做频域变换时会遭遇严重相消。现在从分块速度直接变换，对保留模态重做质量正交化，以复 SVD 和 Parseval 双重核验。
4. 同相位差值优先在同相位原始样本内计算，避免脉动均值吞掉小幅跨拍信号。标量屏蔽、常量流场及不完整作业均有单独测试。
5. 线探针不能把无定义节点的强度插值为有效值，阈值不能把发散的 RRT 选为零。可视化要保留合法的数值零。

### 运行环境差异

主环境的测试同时将警告视作错误。另在 Python 3.12、NumPy 2.0.2、SciPy 1.13.1、VTK 9.4.2、PyVista 0.46.4 和 h5py 3.11.0 上检查了兼容性。两种环境均测试了离屏 PyVista 剖面。旧版 NumPy 在本机 Accelerate 上对有限输入的矩阵积报除零、溢出和无效运算警告。用固定随机种子 29820 对四组乘积逐项比较，`@` 和 `np.einsum("ij,jk->ik", x, y, optimize=False)` 的最大绝对差为 0。参见 [NumPy 的相关讨论](https://github.com/numpy/numpy/issues/30162)。推荐在 Apple Silicon 上用新环境。未全局屏蔽浮点警告，遇到非有限值仍应检查输入与数值尺度。
